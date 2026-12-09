# #2433: tok/s / TTFT p50 / ITL p99 per cell of each run folder (bench/results/s2433/<host>/<run>), Poisson rate in brackets.
import json, sys, os, glob
root = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
for run in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
    for f in sorted(glob.glob(os.path.join(root, run, '*.json'))):
        d = json.load(open(f))
        label, cell = os.path.basename(f).rsplit('.', 2)[0], os.path.basename(f).rsplit('.', 2)[1]
        rate = f" (rate {d['rate']:.2f}/s)" if d.get('rate') else ''
        print(f"{run:10} {label:32} {cell:12} {d['agg_tok_s']:6.0f} / {d['ttft_p50_ms']:5.0f} / {d['itl_p99_ms']:6.1f}{rate}")
