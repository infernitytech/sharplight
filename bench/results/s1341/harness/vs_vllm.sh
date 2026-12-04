#!/bin/bash
# #1341: 128 x 128 (base_*), 256 x 128 (w_*) and vLLM 0.33.0's cutlass_scaled_mm (vllm_scaled_mm.py) at 2,048 rows, alternating, three rounds.
# usage: ./vs_vllm.sh > vs_vllm.txt (vLLM venv in ~/.venvs/vllm)
declare -A S=([in]="inproj:5120:16384" [qkv]="qkv:5120:14336" [o]="o:6144:5120" [dn]="down:17408:5120" [gu]="gate_up:5120:34816")
for r in 1 2 3; do for k in in qkv o dn gu; do
  for c in base w; do [ -x ./${c}_$k ] && echo "$k $c $(SUSN=1500 NOCHECK=1 ./${c}_$k 2048 5 | tr '\n' ' ')"; done
  echo "$k vllm $(SUSN=1500 SHAPES=${S[$k]} ~/.venvs/vllm/bin/python vllm_scaled_mm.py 2048 2>/dev/null | grep cutlass_scaled_mm)"
done; done
