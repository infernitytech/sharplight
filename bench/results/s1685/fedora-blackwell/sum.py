import json,sys,glob,os
for f in sorted(glob.glob(sys.argv[1]+"/*.json")):
    if "textcheck" in f: continue
    j=json.load(open(f))
    if "agg_tok_s" not in j: continue
    print(f"{os.path.basename(f)[:-5]:42} tok/s {j['agg_tok_s']:7.1f} ttft50 {j['ttft_p50_ms']:7.0f} ttft95 {j['ttft_p95_ms']:7.0f} itl50 {j['itl_p50_ms']:6.1f} p95 {j['itl_p95_ms']:6.1f} p99 {j['itl_p99_ms']:6.1f}")
