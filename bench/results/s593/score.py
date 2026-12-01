# Scores tile speeds / stream-K fixups with bench/results/s500/pick.py's model on a sweep (#593): sum over the points of (pick / best - 1),
# and the per-point picks of the given constants. usage: score.py <sweep> <SMs> [s1 s3 fixup] ...
import sys, os, io, contextlib, runpy
argv = sys.argv; sys.argv = [argv[0], argv[1], argv[2]]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(os.path.join(os.path.dirname(__file__), '..', 's500', 'pick.py'))
score = g['score']; n = len(g['d'])
sets = [tuple(map(float, argv[i:i + 3])) for i in range(3, len(argv), 3)] or [(.86, .78, 8)]
for s1, s3, f in sets:
    t = score({0: 1, 1: s1, 3: s3}, f, len(sets) == 1)
    print(f'speeds 1.0 / {s1} / {s3}, fixup {f:g}: sum {t:.3f}, mean {100 * t / n:.2f} % off the best')
