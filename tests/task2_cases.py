import contextlib
def boxes(x1=4.0, x2=8.0, w=.15, W_=.435): return ((x1, x1 + .3, -w, w), (x2, x2 + .3, W_ - w, W_ + w))
def go(name, full=False, **kw):
    kw.setdefault('boxes', boxes(W_=kw.get('width', .435))); kw.setdefault('width', .435); kw.setdefault('end', 10.0)
    kw.setdefault('track', .9); kw.setdefault('tau', .5)   # measured on the real robot, 08:54 and 08:57 runs
    b = io.StringIO(); track = []; world = {}; step = World.step
    def spy(w, dt=.005):
        step(w, dt); track.append((w.x, w.y, w.p, w.out[2], w.out[0], w.out[1]))
    World.step = spy
    try:
        with contextlib.redirect_stdout(b): case(name, main=lambda: F.main(F2.TwoLaneRun), **kw)
    finally: World.step = step
    text = b.getvalue(); ls = text.splitlines(); run = [t for t in track if t[3] == 3]
    def err(lo, hi, c): v = [100 * (t[1] - c) for t in run if lo < t[0] < hi]; return f'{min(v):+.1f}..{max(v):+.1f}' if v else '--'
    c = kw['width']
    print(f'{name:26s} {ls[-1][4:]}\n      cm from centre: right 2-2.8 m {err(2,2.8,0)} | left 4.7-6.7 m {err(4.7,6.7,c)} | right 8.8-10 m {err(8.8,10,0)} | steepest {max([abs(math.degrees(t[2])) for t in run] or [0]):.0f} deg | {len(run)*.005:.0f} s')
    end = next((i for i, t in enumerate(run) if t[1] > .25), None)
    def near(b):  # gap in cm between the robot outline (30 cm wide, 40 cm ahead of the axle, 10 cm behind) and a box
        return 100 * min([math.hypot(max(b[0] - X, 0, X - b[1]), max(b[2] - Y, 0, Y - b[3])) for x, y, p in (r[:3] for r in run[::6]) if b[0] - .8 < x < b[1] + .8 for u in (-.1, 0, .1, .2, .3, .4) for v in (-.15, 0, .15) for X, Y in ((x + u * math.cos(p) - v * math.sin(p), y + u * math.sin(p) + v * math.cos(p)),)] or [9])
    print(f'      outline gap: box 1 {near(kw["boxes"][0]):.0f} cm, box 2 {near(kw["boxes"][1]):.0f} cm' if len(kw['boxes']) > 1 else '      outline gap: --')
    def centred(i, c):
        bad = [t[0] for t in run[i:] if t[0] < run[i][0] + 2.6 and abs(t[1] - c) > .04]; return (bad[-1] if bad else run[i][0]) - run[i][0]
    if end: print(f'      LEFT lane: centred within 4 cm after {centred(end, c):.2f} m; error 0.6 m after crossing {100 * (next((t[1] for t in run[end:] if t[0] > run[end][0] + .6), 0) - c):+.0f} cm')
    print('      changes:', ' | '.join(l.strip()[4:60] for l in ls if '>>>' in l))
    if full: print(text)
    elif 'FINISHED' not in text: print('      ' + ' / '.join(ls[-4:-1]))
A = [lambda: go('normal', True), lambda: go('off centre, weak motor', y=.03, yaw=d(3), right=.88, cam_yaw=d(1), drift=d(.05)),
 lambda: go('wide lanes 47 cm apart', width=.47), lambda: go('narrow lanes 40 cm apart', width=.40), lambda: go('sensor misses 30%', miss=.3, seed=4),
 lambda: go('wide boxes 40 cm', boxes=boxes(w=.20)), lambda: go('slow motors', tau=.65), lambda: go('front 25 cm', front=.25),
 lambda: go('wide beam', beam=.42), lambda: go('sensor disconnected', dead=True), lambda: go('camera lost after 1st', gaps=((3.5, 6),)), lambda: go('Pi link lost 3-5 m', lose=(3, 5)),
 lambda: go('third box, right lane', boxes=boxes() + ((9.7, 10., -.15, .15),)), lambda: go('boxes at 3.5 and 7', boxes=boxes(3.5, 7)), lambda: go('check only', args=('--check',)), lambda: go('no boxes', boxes=((50, 51, 0, 1),))]
A += [lambda: go('REAL sensor noise', noise=1.), lambda: go('REAL noise + 20% missed', noise=1., miss=.2, seed=9), lambda: go('half noise', noise=.5, seed=3), lambda: go('REAL noise, no boxes', noise=1., seed=5, boxes=((50, 51, 0, 1),))]
A += [lambda: go('turns left at half rate', left_turn=.5), lambda: go('turns badly both ways', track=1.5), lambda: go('half left + REAL noise', left_turn=.5, noise=1., seed=11), lambda: go('turns easily', track=.5, tau=.25)]
EDGE = ((6.85, 6.95, .94, 1.04),)  # the wall edge heard on the real track
A += [lambda: go('wall edge', boxes=boxes() + EDGE), lambda: go('wall edge, half left', boxes=boxes() + EDGE, left_turn=.5), lambda: go('wall edge, camera yaw', boxes=boxes() + EDGE, cam_yaw=d(1.5), drift=d(.08)), lambda: go('wall edge, bad turning', boxes=boxes() + EDGE, track=1.5, noise=.5)]
A += [lambda: go('IMU 5 deg off', slip=(1.0, 2.0, .09)), lambda: go('IMU -5 deg off', slip=(1.0, 2.0, -.09)), lambda: go('IMU 5 off, bad turning', slip=(1.0, 2.0, .09), track=1.5, noise=.3), lambda: go('IMU 5 off, half left', slip=(1.0, 2.0, .09), left_turn=.5)]
A += [lambda: go('IMU 5 off before change', slip=(.5, 1.4, .09)), lambda: go('same, bad turning', slip=(.5, 1.4, .09), track=1.5)]
n = int(os.environ['TASK2'])
for f in A[n - 1::4]: f()
