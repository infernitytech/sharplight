#!/bin/bash
# Section 240. MAIN / M164 / PARENT = checkouts (Release builds of samples/Sharplight.Cli and tests/Sharplight.Vulkan.Tests; PARENT = 49efba63
# with BenchTests.cs of 9c04ada0, M164 = 9c04ada0); VKDEV = Vulkan enumeration index of the GPU; MODEL = Qwen3.8-27B-FP8 directory.
#   run.sh model|micro|plans|prefill [rounds]
MODEL=${MODEL:-~/models/hf/Qwen3.8-27B-FP8}; VKDEV=${VKDEV:-1}; N=${2:-2}
declare -A B=([parent]=$PARENT [m164]=$M164 [main]=$MAIN [main_w0]=$MAIN)
quiet() {  # wait until no other process uses more than 5 % of the SMs
  for _ in $(seq 60); do s=$(nvidia-smi pmon -c 1 -s u | awk '!/^#/ && $4 ~ /^[0-9]+$/ {s += $4} END {print s + 0}'); [ "$s" -le 5 ] && return; sleep 2; done; echo "(busy: $s % SM)"
}
env_of() { [ $1 = main_w0 ] && echo SHARPLIGHT_DELTA_CHUNK_MACROS=WORD_FRAGS=0; }
cli() {  # build provider T profile extra-env...
  local b=$1 p=$2 t=$3 prof=$4; shift 4
  env $(env_of $b) SHARPLIGHT_VK_DEVICES=$VKDEV SHARPLIGHT_CUDA_PROFILE=$prof SHARPLIGHT_VK_PROFILE=$prof "$@" \
    ${B[$b]}/samples/Sharplight.Cli/bin/Release/net11.0/sharplight $MODEL --provider $p --bench $t --ctx $((t + 256)) --batch $t 2>&1
}
us() { awk '/prefill T=/{p=1} /decode x/{p=0} p' $2 | grep -E "$1" | grep -oE "min +[0-9.]+ us" | grep -oE "[0-9.]+" | head -1; }
prof() {  # label build provider T extra-env
  local l=$1; shift; local f=$(mktemp); quiet; local b=$1 p=$2 t=$3; shift 3; cli $b $p $t 1 "$@" > $f
  echo "$l $b $p T=$t $* | state=$(us delta_chunk_state $f) prep=$(us delta_chunk_prep $f) qk=$(us delta_chunk_qk $f) step=$(awk '/prefill T=/{p=1} /decode x/{p=0} p' $f | grep -oE 'GPU time [0-9.]+ ms' | head -1) | $(grep -oE '^prefill [0-9]+ tok: best [0-9]+ ms = [0-9.]+ tok/s' $f)"; rm $f
}
case $1 in
  model) for r in $(seq $N); do for t in 512 2048 8192; do for parts in 2 1; do
    for c in "parent cuda" "m164 cuda" "main_w0 cuda" "main cuda" "parent vulkan" "m164 vulkan" "main vulkan"; do
      prof r$r $c $t SHARPLIGHT_DELTA_CHUNK_PARTS=$parts; done; done; done; done ;;
  plans) for r in $(seq $N); do for t in 512 2048 8192; do for parts in 2 1; do for p in cuda vulkan; do
    for pl in "32 128" "32 256" "16 256" "64 256"; do set -- $pl; [ $1 = 64 ] && [ $p = vulkan ] && continue
      prof r$r main $p $t SHARPLIGHT_DELTA_CHUNK_PARTS=$parts SHARPLIGHT_DELTA_CHUNK_BV=$1 SHARPLIGHT_DELTA_CHUNK_THREADS=$2
      [ $p = cuda ] && prof r$r main_w0 $p $t SHARPLIGHT_DELTA_CHUNK_PARTS=$parts SHARPLIGHT_DELTA_CHUNK_BV=$1 SHARPLIGHT_DELTA_CHUNK_THREADS=$2
    done; done; done; done; done ;;
  prefill) for r in $(seq $N); do for t in 512 2048 8192; do for c in "parent cuda" "main_w0 cuda" "main cuda" "parent vulkan" "main vulkan"; do
    quiet; echo "r$r $c T=$t | $(cli $c $t 0 | grep -E '^prefill')"; done; done; done ;;
  micro) for r in $(seq $N); do for c in "parent cuda" "m164 cuda" "main_w0 cuda" "main cuda" "parent vulkan" "m164 vulkan" "main vulkan"; do set -- $c; quiet
    (cd ${B[$1]}/tests/Sharplight.Vulkan.Tests && env $(env_of $1) SHARPLIGHT_BENCH=1 SHARPLIGHT_TEST_PROVIDER=$2 SHARPLIGHT_VK_DEVICES=$VKDEV \
      dotnet run -c Release --no-build -- -method Sharplight.Vulkan.Tests.BenchTests.ChunkedDeltaRule -showLiveOutput 2>&1 | grep -oE "BENCH delta_chunk .*" | sort -u | sed "s/^/r$r $1 /")
  done; done ;;
esac
