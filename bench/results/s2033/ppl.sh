# #2033: does collapsing per-head FP8 KV scales (compressed-tensors strategy attn_head) to the layer maximum cost accuracy?
# CPU provider, wikitext-2 test split, prompt path 8 x 512 tokens scored from row 256, KL(f16 || x) from the dumped logits.
# Part 2 applies per-head-emulation.patch (temporary, never merged): with SL2033_SCALES set, the CPU CacheWrite rounds every
# value of an f32 cache to E4M3 with its head's scale (SL2033_MODE=perhead) or with the layer maximum (max): an FP8 cache with
# true per-head scales, numerically, without kernels.
cd "$(git rev-parse --show-toplevel)"
W=${SHARPLIGHT_SCRATCH:-/tmp/sharplight}/2033; mkdir -p $W
B=bench/PplBench/bin/Release/net11.0/PplBench
M=${MODEL:-~/models/hf/Llama-3.1-8B-Instruct-KV-FP8-attn_head-static_minmax}
T=${TEXT:-wiki.test.raw}
run() { nice $B $M --text $T --provider cpu --seq 512 --tokens 4096 --score-from 256 --bos 1 --dump $W/p-$1.f16 --dump-seqs 8 "${@:2}" 2>&1 | grep -E "Hack|^8 seq|argmax"; }
if [ "$1" != emulate ]; then
  for kv in default f16 f8e4m3_b32 f8e4m3; do a=(); [ $kv != default ] && a=(--kv-type $kv); echo "== prompt $kv"; run $kv "${a[@]}"; done
  exit
fi
# Part 2 (after `git apply bench/results/s2033/per-head-emulation.patch` and rebuilding bench/PplBench):
python3 -I - "$M" > $W/scales.json <<'PY'
import json, struct, glob, sys
out = {}
for f in glob.glob(sys.argv[1] + '/*.safetensors'):
    with open(f, 'rb') as fh:
        n = struct.unpack('<Q', fh.read(8))[0]; h = json.loads(fh.read(n)); base = 8 + n
        for k, v in h.items():
            if k.endswith(('k_scale', 'v_scale')):
                assert v['dtype'] == 'BF16'
                fh.seek(base + v['data_offsets'][0]); raw = fh.read(v['data_offsets'][1] - v['data_offsets'][0])
                out[f"layers.{k.split('.')[2]}.{k[-7]}_cache"] = [struct.unpack('<f', b'\0\0' + raw[i:i + 2])[0] for i in range(0, len(raw), 2)]
json.dump(out, sys.stdout)
PY
echo "== f32"; run f32 --kv-type f32
for mode in max perhead; do echo "== f32 E4M3 emulation $mode"; SL2033_SCALES=$W/scales.json SL2033_MODE=$mode run f$mode --kv-type f32; done
for kv in f32 fmax fperhead f8e4m3 f8e4m3_b32; do echo "== KL f16 || $kv"; $B --compare $W/p-f16.f16 $W/p-$kv.f16 --vocab 128256 --seq 512 --score-from 256; done
