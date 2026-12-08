#!/bin/bash
# #1899: our dual gate / up (F4_QOUT) and down against FlashInfer's tuned CUTLASS (gate / up GEMM + vLLM's silu_and_mul_nvfp4_quant, and
# the GEMM alone; down) at the cap, alternating, ROUNDS rounds at each of ROWS. usage: ./rounds.sh > cap.txt (after ./mk.sh base "")
here=$(cd "$(dirname "$0")" && pwd); . "$here/../fienv.sh"
for r in ${ROUNDS:-1 2}; do for T in ${ROWS:-2048 8192}; do
  echo "# round $r T=$T $(date +%H:%M) $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) C"
  ./cap.sh ./gu_base $T gu
  python -I fi_cap.py $T gu+act,gu 2>/dev/null
  ./cap.sh ./dn_base $T dn
  python -I fi_cap.py $T dn 2>/dev/null
done; done
