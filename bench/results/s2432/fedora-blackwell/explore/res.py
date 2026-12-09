import json,sys,glob,os
for f in sorted(glob.glob(sys.argv[1]+'/*.json')):
    try: j=json.load(open(f))
    except Exception: continue
    if 'agg_tok_s' not in j: continue
    print(os.path.basename(sys.argv[1]),os.path.basename(f).split('.')[-2],'tok/s %.0f ttft p50 %.0f p90 %.0f itl p50 %.1f p95 %.1f p99 %.1f max %.0f'%(j['agg_tok_s'],j['ttft_p50_ms'],j.get('ttft_p90_ms',0),j['itl_p50_ms'],j['itl_p95_ms'],j['itl_p99_ms'],j['itl_max_ms']))
