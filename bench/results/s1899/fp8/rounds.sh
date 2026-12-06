#!/bin/bash
# #1899: the Qwen3.8-27B FP8 prompt GEMMs as the engine launches them (engine.sh: e_* as the engine compiles them, ARMS = prefixes;
# against vLLM 0.33.0's cutlass_scaled_mm (per-token / per-channel, bf16 out), each held
# ~SEC s at the cap, alternating, ROUNDS rounds at each of ROWS. usage: ./rounds.sh > cap.txt (after ./engine.sh e)
declare -A S=([in]="inproj:5120:16384" [qkv]="qkv:5120:14336" [o]="o:6144:5120" [dn]="down:17408:5120" [gu]="gate_up:5120:34816")
for r in ${ROUNDS:-1 2}; do for T in ${ROWS:-2048 8192}; do
  echo "# round $r T=$T $(date +%H:%M) $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) C"
  for k in ${SH:-in qkv o dn gu}; do
    for c in ${ARMS:-e}; do [ -x ./${c}_$k ] && ./cap.sh ./${c}_$k $T "$k $c"; done
    echo "vllm $k $(SEC=${SEC:-8} SHAPES=${S[$k]} ~/.venvs/vllm/bin/python -I vllm_scaled_mm.py $T 2>/dev/null | grep cutlass_scaled_mm)"; sleep ${COOL:-15}
  done
done; done
