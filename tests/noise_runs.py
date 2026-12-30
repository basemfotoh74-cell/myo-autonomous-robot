"""Many runs with the recorded sensor noise: when does the lane change start?"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from world import World, lib
N = int(sys.argv[1])
for noise, miss in ((1., 0.), (1., .2), (.5, .1), (0., .3), (0., .4)):
    first = []; second = []; false = 0; bad = 0; clear = 9; side = 0
    for seed in range(N, N + 12):
        w = World(boxes=((4., 4.3, -.15, .15), (8., 8.3, .285, .585), (6.85, 6.95, .94, 1.04)), width=.435, noise=noise, miss=miss, seed=seed, track=.9, tau=.5, left_turn=(1., .5)[seed % 2])
        lib.core_calibrated(w.core, 1); w.send('M,0.435,2.0'); w.send('L,0,0,10'); w.send('G'); n = 0; peak = 0
        while w.t < 45 and w.out[2] == 3 or w.t < .1:
            w.step(.005); side = max(side, -w.y, w.y - .435); e = lib.core_event(w.core)
            if e and e.startswith(b'CHANGE'):
                n += 1; gap = (4. if n == 1 else 8.) - w.x - w.front; (first if n == 1 else second).append(gap)
                false += gap > 2.15
        bad += w.out[2] != 4 or n != 2; clear = min(clear, w.clear)
    f = lambda v: f'{min(v):.2f}-{max(v):.2f}' if v else '--'
    print(f'noise {noise:.0%} missed {miss:.0%}: change starts at {f(first)} m / {f(second)} m; false starts {false}, failed runs {bad} of 12, closest to a box {100*clear:.0f} cm, furthest outside a lane centre {100*side:.0f} cm', flush=True)
