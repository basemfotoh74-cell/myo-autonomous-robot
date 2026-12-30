#!/usr/bin/env python3
"""Serve the latest lane preview as compressed snapshots through an SSH tunnel."""
import json
from collections import deque
from pathlib import Path
import os
import numpy as np
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from geometry_msgs.msg import Vector3Stamped

PAGE = b"""<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><title>Myo live camera</title>
<style>body{font:18px Arial;background:#171b20;color:#eee;margin:24px}main{display:flex;flex-wrap:wrap;gap:16px}section{flex:1;min-width:280px}img{width:100%;background:#333}h2{font-size:19px}#status{padding:16px 0}</style>
<h1>Myo lane camera</h1><div id="status">Waiting for camera...</div><button onclick="setCenter()">Set current position as center</button><div id="reference"></div><main>
<section><h2>Calibrated camera</h2><img data-name="camera"></section>
<section><h2>Bird's-eye lane view</h2><img data-name="bev"></section>
<section><h2>Binary tape mask</h2><img data-name="mask"></section></main>
<p>White mask pixels are possible dark tape. Black pixels are ignored. Press Ctrl+C in the Pi terminal to stop.</p>
<script>
for(const img of document.querySelectorAll('img')){const next=()=>setTimeout(()=>{img.src='/'+img.dataset.name+'.jpg?t='+Date.now()},40);img.onload=next;img.onerror=()=>setTimeout(next,1000);next()}
async function setCenter(){const r=await fetch("/center",{method:"POST"});document.querySelector("#reference").textContent=(await r.json()).text}
async function status(){try{const r=await fetch('/status');document.querySelector('#status').textContent=(await r.json()).text}catch(e){document.querySelector('#status').textContent='Connection interrupted'}setTimeout(status,1000)}status();
</script>"""


class Preview(Node):
    def __init__(self):
        super().__init__('lane_preview_web')
        self.bridge = CvBridge()
        self.frames = {}
        self.encoded = {}
        self.shown = {}
        self.recording = None
        self.tick = 0
        self.error = None
        self.error_time = 0
        self.lock = threading.Lock()
        self.samples = deque(maxlen=150)
        self.reference = None
        self.reference_path = Path('/myo_reference/center.json')
        self.reference_setup = os.environ.get('MYO_REFERENCE_SETUP', '')
        if self.reference_path.exists():
            saved = json.loads(self.reference_path.read_text())
            if saved.get('setup') == self.reference_setup:
                self.reference = saved
        self.relative_pub = self.create_publisher(Vector3Stamped, '/perception/lane_error_relative', 1)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for name, topic in [('raw', '/camera/color/image_raw'), ('camera', '/camera/color/image_rect'), ('bev', '/perception/lane_debug_image'), ('mask', '/perception/lane_binary_mask')]:
            self.create_subscription(Image, topic, lambda msg, key=name: self.frames.update({key: msg}), qos)
        self.create_subscription(Vector3Stamped, '/perception/lane_error', self.on_error, qos)
        self.create_timer(0.08, self.encode)

    def on_error(self, msg):
        with self.lock:
            self.error = msg.vector
            self.error_time = time.monotonic()
            self.samples.append((self.error_time, msg.vector.x, msg.vector.y, msg.vector.z))
            reference = self.reference
        relative = Vector3Stamped()
        relative.header = msg.header
        relative.vector.z = msg.vector.z
        if msg.vector.z >= 2 and reference is not None:
            relative.vector.x = msg.vector.x - reference['lateral_m']
            delta = msg.vector.y - reference['heading_rad']
            relative.vector.y = math.atan2(math.sin(delta), math.cos(delta))
        else:
            relative.vector.z = 0.0
        self.relative_pub.publish(relative)

    def encode(self):
        # task1_final writes the folder name here while the robot is driving.
        self.tick += 1
        flag = Path('/myo_reference/.recording')
        try:
            self.recording = Path('/myo_reference') / flag.read_text().strip() if flag.exists() else None
            if self.recording is not None:
                self.recording.mkdir(exist_ok=True)
        except OSError:
            self.recording = None
        for name, msg in list(self.frames.items()):
            # Never repeat an old picture: a stopped camera must not look alive.
            if self.shown.get(name) is msg:
                continue
            self.shown[name] = msg
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if msg.encoding == 'rgb8':
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            height, width = frame.shape[:2]
            if width > 480:
                frame = cv2.resize(frame, (480, round(height * 480 / width)))
            ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                if self.recording is not None and self.tick % 3 == 0 and name != 'raw':
                    (self.recording / f'{time.time():.3f}_{name}.jpg').write_bytes(jpeg.tobytes())
                with self.lock:
                    self.encoded[name] = (jpeg.tobytes(), time.monotonic())


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split('?')[0]
        node = self.server.preview
        if path == '/':
            payload, content_type, status = PAGE, 'text/html', 200
        elif path == '/status':
            with node.lock:
                error, age = node.error, time.monotonic() - node.error_time
                reference = node.reference
            text = 'Waiting for lane messages'
            if error is not None and age < 2:
                text = ('Lane lost - both tape boundaries must be detected' if error.z < 2 else
                        f'Lateral error {100*error.x:+.1f} cm | Heading {math.degrees(error.y):+.1f} deg | Lines {int(error.z)}')
            if error is not None and age < 2 and error.z >= 2 and reference is not None:
                delta = error.y - reference['heading_rad']
                angle = math.atan2(math.sin(delta), math.cos(delta))
                text = f"Relative to saved center: {100*(error.x-reference['lateral_m']):+.1f} cm | Heading {math.degrees(angle):+.1f} deg | Lines {int(error.z)}"
            elif error is not None and error.z >= 2 and reference is None:
                text += ' | Center reference not set'
            payload, content_type, status = json.dumps({'text': text, 'reference': reference}).encode(), 'application/json', 200
        else:
            with node.lock:
                item = node.encoded.get(path.strip('/').removesuffix('.jpg'))
            if item and time.monotonic() - item[1] < 2:
                payload, content_type, status = item[0], 'image/jpeg', 200
            else:
                payload, content_type, status = b'Waiting for fresh image', 'text/plain', 503
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        if self.path != '/center':
            self.send_error(404)
            return
        node = self.server.preview
        with node.lock:
            recent = [item for item in node.samples if time.monotonic() - item[0] < 6]
        good = np.array([[item[1], item[2]] for item in recent if item[3] == 2])
        message = 'Keep the camera still with both tapes visible for six seconds, then try again.'
        status = 409
        if len(good) >= 25 and len(good) >= 0.7 * len(recent):
            spread = np.percentile(good, 90, axis=0) - np.percentile(good, 10, axis=0)
            if spread[0] <= 0.03 and spread[1] <= math.radians(6):
                center = np.median(good, axis=0)
                reference = {'lateral_m': float(center[0]), 'heading_rad': float(center[1]),
                             'setup': node.reference_setup, 'saved_at': time.time(),
                             'samples': len(good)}
                try:
                    node.reference_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = node.reference_path.with_suffix('.tmp')
                    temporary.write_text(json.dumps(reference, indent=2))
                    temporary.replace(node.reference_path)
                    with node.lock:
                        node.reference = reference
                    message = 'Center saved. Readings now show changes relative to this position.'
                    status = 200
                except OSError as exc:
                    message = f'Could not save the reference: {exc}'
                    status = 500
            else:
                message = 'Readings are still changing too much. Keep the camera still and both tapes clear.'
        payload = json.dumps({'text': message}).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def main():
    rclpy.init()
    node = Preview()
    server = ThreadingHTTPServer(('127.0.0.1', 8765), Handler)
    server.daemon_threads = True
    server.preview = node
    threading.Thread(target=server.serve_forever, daemon=True).start()
    node.get_logger().info('Camera browser viewer listening on 127.0.0.1:8765; connect through SSH forwarding.')
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        server.shutdown()
        server.server_close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
