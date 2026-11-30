#!/bin/bash
# usage: run.sh provider T out model   (DLL = cli dll; set SHARPLIGHT_VK_DEVICES and CUDA_VISIBLE_DEVICES to the GPU)
export DOTNET_ROOT=~/.local/share/dotnetup/dotnet PATH=~/.local/share/dotnetup/dotnet:$PATH
P=$1; T=$2; OUT=$3; M=$4
DLL=${DLL:-$(dirname "$0")/../../../samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll}
SHARPLIGHT_CUDA_PROFILE=1 SHARPLIGHT_VK_PROFILE=1 dotnet $DLL "$M" --provider $P --bench $T --ctx $((T+256)) --batch $T > $OUT 2>&1
us() { grep -E "$1" $OUT | head -1 | grep -oE "min +[0-9.]+ us" | grep -oE "[0-9.]+"; }
pp=$(grep -E "^prefill [0-9]+ tok" $OUT | grep -oE "best [0-9]+ ms = [0-9.]+ tok/s|median of 5: [0-9.]+ ms = [0-9.]+ tok/s" | tr "\n" " ")
echo "state=$(us delta_chunk_state) prep=$(us delta_chunk_prep) qk=$(us delta_chunk_qk) segpass=$(us segpass) segfix=$(us segfix) | $pp"
