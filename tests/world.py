"""Robot, motors, IMU, encoders and tape for testing. Truth: lane centre is y = 0."""
import ctypes, math, os, random
lib = ctypes.CDLL(os.environ['CORE_LIB'])
lib.core_new.restype = ctypes.c_void_p; lib.core_event.restype = ctypes.c_char_p; lib.core_event.argtypes = [ctypes.c_void_p]
lib.core_receive.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
lib.core_step.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_double, ctypes.c_float, ctypes.POINTER(ctypes.c_int)]
lib.core_telemetry.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint32]
lib.core_calibrated.argtypes = [ctypes.c_void_p, ctypes.c_int]; lib.core_wants_calibration.argtypes = [ctypes.c_void_p]
lib.core_range.argtypes = [ctypes.c_void_p, ctypes.c_float]
def msg(body):
    s = 0
    for v in body.encode(): s ^= v
    return f'${body}*{s:02X}'.encode()
import re
NOISE = [int(m) / 5800 for m in re.findall(r'PING,\d+,(\d+)', open(os.path.join(os.path.dirname(__file__), '../data/real_runs/ultrasonic_noise_0845.txt'), errors='ignore').read())]
class World:
    def __init__(w, y=0.0, yaw=0.0, right=1.0, fade=0.0, end=99.0, gaps=(), cam_yaw=0.0, drift=0.0, scale=0.0, tau=.2, seed=0, stall=None, boxes=(), width=None, front=.40, ahead=.35, miss=0.0, beam=.26, dead=False, noise=0.0, track=.3514, left_turn=1.0, slip=None):
        w.slip = slip
        w.x, w.y, w.p = 0.0, y, yaw; w.vl = w.vr = 0.0; w.r = random.Random(seed)
        w.right, w.fade, w.end, w.gaps, w.cam, w.drift, w.scale, w.tau, w.stall = right, fade, end, gaps, cam_yaw, drift, scale, tau, stall
        w.ahead = ahead; w.boxes, w.width, w.front, w.miss, w.beam, w.dead, w.noise = boxes, width, front, miss, beam, dead, noise; w.hint = None; w.clear = 9.0; w.n = 0
        w.track, w.left_turn = track, left_turn
        w.imu = 0.0; w.t = 0.0; w.core = lib.core_new(); w.out = (ctypes.c_int * 3)()
    def step(w, dt=.005):
        w.t += dt; k = max(.3, 1 - w.fade * w.x)
        if w.stall and w.stall[0] < w.t < w.stall[1]: k = 0
        for side, pwm, s in (('vl', w.out[0], k), ('vr', w.out[1], k * w.right)):
            goal = math.copysign(max(0.0, .0026 * (abs(pwm) * s - (22 if w.track < .5 else 5))), pwm); v = getattr(w, side); setattr(w, side, v + (goal - v) * dt / w.tau)
        v, om = (w.vl + w.vr) / 2, (w.vr - w.vl) / w.track; om *= w.left_turn if om > 0 else 1
        w.p += om * dt; w.x += v * math.cos(w.p) * dt; w.y += v * math.sin(w.p) * dt; w.imu += (om + w.drift) * dt
        if w.slip and w.slip[0] < w.x < w.slip[1]: w.imu += w.slip[2] * v * dt / (w.slip[1] - w.slip[0])
        lib.core_step(w.core, int(w.t * 1000), dt, w.vl * dt * (1 + w.scale), w.vr * dt * (1 - w.scale), w.imu,
                      math.degrees(om + w.drift) + w.r.gauss(0, .3), w.out)
        w.n += 1
        if w.n % 12 == 0: lib.core_range(w.core, w.sonar())
        for x0, x1, y0, y1 in w.boxes:   # gap between the 30 cm wide robot and every box
            for a in (-.08, .08, .24, w.front):
                for b in (-.15, 0., .15):
                    px, py = w.x + a * math.cos(w.p) - b * math.sin(w.p), w.y + a * math.sin(w.p) + b * math.cos(w.p)
                    w.clear = min(w.clear, math.hypot(max(x0 - px, 0, px - x1), max(y0 - py, 0, py - y1)))
    def sonar(w):
        if w.dead: return -2.0
        if w.r.random() < w.miss: return -1.0
        sx, sy, best = w.x + w.front * math.cos(w.p), w.y + w.front * math.sin(w.p), 9.0
        for x0, x1, y0, y1 in w.boxes:
            for i in range(11):
                px, py = x0, y0 + (y1 - y0) * i / 10; d = math.hypot(px - sx, py - sy)
                if px > sx and abs(math.atan2(py - sy, px - sx) - w.p) < w.beam: best = min(best, d)
        if w.r.random() < w.noise: best = min(best, w.r.choice(NOISE))
        return best + w.r.gauss(0, .01) if best < 4 else -1.0
    def send(w, body): return lib.core_receive(w.core, msg(body), int(w.t * 1000))
    def camera(w):
        """(valid, lateral, heading, tape end distance or None) as the real detector reports them."""
        def tape(a): return a < w.end and not any(g <= a < h for g, h in w.gaps)
        seen = [i * .02 for i in range(13, 66)]; cx = w.x + w.ahead * math.cos(w.p); cy = w.y + w.ahead * math.sin(w.p); on = [d for d in seen if tape(cx + d)]
        if len(on) * .02 < .27: return False, 0.0, 0.0, None
        h = -w.p + w.cam; lat = -cy / math.cos(w.p) + .75 * math.tan(-w.p) + .75 * w.cam
        if w.width:
            if abs(h) > .6: return False, 0.0, 0.0, None
            want = w.hint or (0.0, 0.0); lat = min((lat + c / math.cos(w.p) for c in (0.0, w.width)), key=lambda v: abs(v - want[0]))
            if abs(lat) > .35 or (w.hint and (abs(lat - want[0]) > .15 or abs(h - want[1]) > .21)): return False, 0.0, 0.0, None
        edge = next((d for d in seen if tape(cx + d) and not any(tape(cx + d + e) for e in (.03, .07, .11, .15))), None)
        if edge is not None and edge + .16 > 1.3: edge = None
        return True, lat + w.r.gauss(0, .005), h + w.r.gauss(0, .008), edge
