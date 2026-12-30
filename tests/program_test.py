"""Run the REAL task1_final.py against the ESP32 code, with virtual time and stubbed ROS."""
import sys, os, types, time, math, ctypes, io, select as real_select
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.environ['SCRIPTS'])
from world import World, lib, msg
class V: pass
class Msg:
    def __init__(m): m.header=V(); m.header.stamp=V(); m.vector=V(); m.pose=V(); m.pose.pose=V(); m.pose.pose.position=V(); m.pose.pose.orientation=V(); m.twist=V(); m.twist.twist=V(); m.twist.twist.linear=V()
def mod(n, **k):
    m = types.ModuleType(n); m.__dict__.update(k); sys.modules[n] = m; return m
subs = {}
class Node:
    def __init__(s, n): pass
    def create_publisher(s, kind, topic, depth):
        def publish(m):
            if topic == '/perception/lane_hint' and hasattr(m.vector, 'x'): W.hint = (m.vector.x, m.vector.y)
        return types.SimpleNamespace(publish=publish)
    def create_subscription(s, t, topic, cb, q): subs[topic] = cb
    def get_clock(s): return types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: None))
    def destroy_node(s): pass
W = None; out = []; inbox = b''; q = []; k = 0; wait = {'hello': 0, 'cal': 0}; T0 = 1000.0; drop = None
def advance(sec):
    global k, inbox
    end = W.t + sec
    while W.t < end:
        W.step(); k += 1; now = int(W.t * 1000)
        if lib.core_wants_calibration(W.core):
            wait['cal'] = wait['cal'] or W.t + 1.6
            if W.t > wait['cal']: W.imu = 0; lib.core_calibrated(W.core, 1); wait['cal'] = 0
        e = lib.core_event(W.core)
        if e: out.append(msg('E,' + e.decode()) + b'\n')
        if W.out[2] == 0 and W.t > wait['hello']: wait['hello'] = W.t + 1; out.append(msg('E,HELLO_LANE1') + b'\n')
        if k % 4 == 0: b = ctypes.create_string_buffer(160); lib.core_telemetry(W.core, b, 160, now); out.append(b.value)
        if k % 8 == 0: q.append((W.t, W.camera()))
def spin_once(n, timeout_sec=0):
    advance(timeout_sec)
    while q and W.t - q[0][0] > float(os.environ.get('CAM_DELAY', '.15')):
        t, c = q.pop(0); m = Msg(); a = T0 + t; m.header.stamp.sec = int(a); m.header.stamp.nanosec = int((a % 1) * 1e9)
        m.vector.x, m.vector.y, m.vector.z = c[1], c[2], 2.5 * c[0]; subs['/perception/lane_error'](m)
mod('rclpy', init=lambda: None, spin_once=spin_once, try_shutdown=lambda: None); mod('rclpy.node', Node=Node)
mod('geometry_msgs'); mod('geometry_msgs.msg', Vector3Stamped=Msg); mod('nav_msgs'); mod('nav_msgs.msg', Odometry=Msg)
import task1_final as F, task2_run as F2
F.time = types.SimpleNamespace(time=lambda: T0 + W.t, monotonic=lambda: W.t, sleep=lambda s: advance(s), strftime=lambda f: 'x')
BaseLink = F.Link
class Link(BaseLink):
    def __init__(s, port): s.buffer = b''; s.fd = -1
    def reset(s): s.buffer = b''
    def send(s, body):
        if drop and drop[0] < W.x < drop[1]: return
        lib.core_receive(W.core, msg(body), int(W.t * 1000))
    def read(s):
        data = b''.join(out); out.clear()
        if drop and drop[0] < W.x < drop[1]: data = b''
        r, w = os.pipe(); os.set_blocking(r, False); os.write(w, data[:60000] + b'xx$T,garbage*00\n'); os.close(w); s.fd = r
        try: return BaseLink.read(s)
        finally: os.close(r)
F.Link = Link; F2.time = F.time
class Stdin:   # GO, then the terminal disappears (or Enter at a chosen distance)
    def __init__(s, enter=None): s.n = 0; s.enter = enter
    def readline(s): s.n += 1; return 'GO\n' if s.n == 1 else ('\n' if s.enter else '')
def sel(r, w, x, t): i = r[0]; return ([i] if (i.n == 0 or (i.n == 1 and W.x > (i.enter or .5))) else [], [], [])
F.select = types.SimpleNamespace(select=sel); F.signal = types.SimpleNamespace(signal=lambda *a: None, SIGHUP=1, SIG_IGN=1)
def case(name, enter=None, lose=None, args=(), main=None, **kw):
    global W, k, drop
    print('=====', name); W = World(**kw); k = 0; out.clear(); q.clear(); wait.update(hello=0, cal=0); drop = lose
    sys.stdin = Stdin(enter); sys.argv = ['x', *args]; r = (main or F.main)(); advance(1); print(f'--> code {r}; TRUE stop {W.x:.2f} m, {100*W.y:+.1f} cm from centre, motors {W.out[0]}/{W.out[1]}' + (f', closest to a box {100*W.clear:.0f} cm' if W.boxes else ''))
d = math.radians
if os.environ.get('TASK2'):
    exec(open(os.path.join(os.path.dirname(__file__), 'task2_cases.py')).read()); sys.exit()
case('normal, Wi-Fi lost while driving', y=.04, yaw=d(3), right=.9, cam_yaw=d(1), gaps=((3, 4.5),), drift=d(.05), end=10.0)
import contextlib
def quiet(*a, **kw):
    b = io.StringIO()
    with contextlib.redirect_stdout(b): case(*a, **kw)
    ls = b.getvalue().splitlines(); print(ls[0]); print('\n'.join(ls[-3:]))
quiet('Enter pressed at 2 m', enter=2.0); quiet('USB cable silent 4-6 m', lose=(4, 6)); quiet('check only', args=('--check',)); quiet('robot 14 cm off', y=.14); quiet('no tape at all', end=0.0); quiet('motors dead', stall=(0, 99))
