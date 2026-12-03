#!/bin/bash
# #1274: builds harness.cu for <kernel.cu> (2 x 4 warps as given) and its 4 x 2 copy, compares outputs at T = 12 / 70 / 300.
# run2.sh kernelfile : builds 2x4 (as is) and 4x2, compares
f=$1
sed 's/^#define F4_WM 2$/#define F4_WM 4/; s/^#define F4_WN 4$/#define F4_WN 2/' $f > ${f%.cu}_42.cu
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -gencode arch=compute_120f,code=sm_120f -DKSRC="\"$f\"" -o hA harness.cu
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -gencode arch=compute_120f,code=sm_120f -DKSRC="\"${f%.cu}_42.cu\"" -o hB harness.cu
for t in 12 70 300; do ./hA $t oA >/dev/null; ./hA $t oA2 >/dev/null; ./hB $t oB >/dev/null; echo "$f t=$t A-vs-B: $(cmp -s oA oB && echo same || echo DIFF) A-rerun: $(cmp -s oA oA2 && echo same || echo DIFF)"; done
