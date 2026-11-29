cd "$(dirname "$0")/../../../.."
M=~/models/gguf/Mistral-7B-Instruct-v0.3/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf; CLI=samples/Sharplight.Cli/bin/Release/net11.0/sharplight
mkdir -p /tmp/s155l; i=0
for f in docs/cuda.md docs/kv-cache.md docs/model-format.md; do i=$((i+1)); head -c 2400 $f > /tmp/s155l/p$i.txt; done
for i in 1 2 3; do P="$(cat /tmp/s155l/p$i.txt)"
 $CLI $M --provider cuda -p "$P" --logits /tmp/s155l/new$i.bin > /tmp/s155l/new$i.log 2>&1
 SHARPLIGHT_NATIVE_MMQ=0 $CLI $M --provider cuda -p "$P" --logits /tmp/s155l/old$i.bin > /tmp/s155l/old$i.log 2>&1
 $CLI $M --provider cpu -p "$P" --logits /tmp/s155l/cpu$i.bin > /tmp/s155l/cpu$i.log 2>&1
done
