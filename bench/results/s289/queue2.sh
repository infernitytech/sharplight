#!/bin/bash
# Queue 2 of #671: three more unpinned pairs (with the shape_row_ms / shape_record_ms profile columns), then two pairs with the
# prompt chunk pinned to 200 rows (the priced chunk rule's choice taken out).
cd "$(dirname "$0")"
M=~/models/gguf/Qwen3-8B/Qwen3-8B-Q8_0.gguf
FIRST_PAIR=4 ./ab.sh qwen3-8b-q8 $M 3
./ab.sh qwen3-8b-q8-pc200 $M 2 --prefill-chunk 200
echo queue2-done
