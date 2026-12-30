import sys, math, os
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.environ['SCRIPTS'])
from world import World, lib
from lane_fusion import LaneFusion
def run(delay=.45, fps=25, false_at=None, **kw):
    w = World(**kw); f = LaneFusion(); lib.core_calibrated(w.core, 1); q = []; k = 0; go = False; log = []; T = 0
    while w.t < 60:
        w.step(); k += 1
        if k % 4 == 0:
            import ctypes; b = ctypes.create_string_buffer(140); lib.core_telemetry(w.core, b, 140, int(w.t * 1000))
            i = b.value.decode().strip()[1:].split('*')[0].split(','); f.add_pose(w.t, float(i[3]), float(i[4]), float(i[5]))
        if k % int(200 / fps) == 0:
            m = w.camera()
            if false_at and false_at[0] < w.x < false_at[1]: m = (True, .3, .2, None)
            q.append((w.t, m))
        while q and w.t - q[0][0] > delay:
            t, m = q.pop(0)
            f.add_frame(t, m[0], m[1], m[2])
            if m[3] and go: f.add_end(t, m[3])
        if k % 8 == 0 and w.t > 1.5: w.send(f'L,{f.s[0]:.4f},{f.s[1]:.5f},{f.goal:.3f}')
        if not go and w.t > 3: go = bool(w.send('G')); T = w.t
        if go: log.append((w.x, w.y, w.p, (w.vl + w.vr) / 2))
        if go and w.out[2] >= 4 and w.vl + w.vr < .01: break
    e = lib.core_event(w.core); late = [abs(a[1]) for a in log if a[0] > 1.5]; far = [abs(a[1]) for a in log if a[0] > 3]
    start = kw.get('y', 0); over = max([0] + [-a[1] * (1 if start > 0 else -1) for a in log if a[0] < 4]) if abs(start) > .01 else 0
    s = [a[1] for a in log if a[0] > 2]; signs = [v for v in s if abs(v) > .01]; z = sum(1 for a, b in zip(signs, signs[1:]) if a * b < 0)
    return dict(stop=round(w.x, 2), why=(e or b'?').decode(), after1_5=round(100 * max(late or [9]), 1), after3=round(100 * max(far or [9]), 1), overshoot=round(100 * over, 1), swings=z, sec=round(w.t - T, 1), vmax=round(max(a[3] for a in log), 2) if log else 0)
d = math.radians
cases = {
 'perfect': {}, 'start 5cm left': dict(y=.05), 'start 5cm right +4deg': dict(y=-.05, yaw=d(4)), 'start 5cm left +5deg': dict(y=.05, yaw=d(5)),
 'weak right motor 25%': dict(right=.75, y=.03), 'battery fading': dict(right=.9, fade=.04), 'camera yaw 2deg': dict(cam_yaw=d(2)), 'camera yaw -1.5deg': dict(cam_yaw=d(-1.5), y=.03),
 'gyro drift + encoders 1%': dict(drift=d(.08), scale=.01), 'slow camera .8s 12fps': dict(delay=.8, fps=12.5, y=.04), 'slow motors': dict(tau=.4, y=.05),
 'no tape 3-5m': dict(gaps=((3, 5),), drift=d(.05), cam_yaw=d(1), y=.03), 'many gaps': dict(gaps=((2, 2.6), (4, 4.8), (6, 7.5)), cam_yaw=d(1)),
 'tape ends 5m': dict(end=5, cam_yaw=d(1), drift=d(.05)), 'tape ends 9.6m': dict(end=9.6), 'tape ends 10m': dict(end=10.0),
 'false lane 4-5m': dict(false_at=(4, 5)), 'motor power gone 1.5s': dict(stall=(8, 9.5)), 'all bad': dict(y=-.05, yaw=d(-4), right=.85, fade=.03, drift=d(.08), scale=.01, cam_yaw=d(1.5), gaps=((3, 4.5),), delay=.6)}
bad = 0
for n, kw in cases.items():
    rs = [run(seed=s, **kw) for s in range(3)]; r = max(rs, key=lambda r: r['after1_5']); print(f'{n:26s}', r)
