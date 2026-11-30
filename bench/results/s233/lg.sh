#!/usr/bin/env bash
# Last-token logits, placement and peak VRAM of the base and the new CLI at the same flag (#471).
# usage: lg.sh <base-cli> <new-cli> <prompt-file> <model.gguf> <base --gpu-mem> <new --gpu-mem> <cuda|vulkan>
# Pick the new flag so that the "slot 0" lines match: the same placement, whose logits must then be equal.
here=$(cd "$(dirname "$0")" && pwd); export R=${R:-$(mktemp -d)}
run() {
  "$here/peak.sh" "$1" "$2" "$5" --provider "$6" --gpu-mem "$3" --batch 2048 -p "$(cat "$4")" --ctx 4096 --cpu-offload --logits "$R/$1.bin"
  grep -a "^slot 0" "$R/$1.log"; sha256sum < "$R/$1.bin"
}
run base "$1" "$5" "$3" "$4" "$7"
run new "$2" "$6" "$3" "$4" "$7"
