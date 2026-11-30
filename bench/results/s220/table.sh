cd $WORK/out
printf "%-5s %-5s %10s %10s %10s %10s %10s\n" model type cpu-c1024 cpu-c8 cuda-c1024 cuda-c1 cuda-c6
for m in qwen smol; do for t in q8_0 q6_k q5_k q5_1 q5_0 q4_k q4_1 q4_0 f16 bf16; do
 row="$m $t"; for v in cpu-c1024 cpu-c8 cuda-c1024 cuda-c1 cuda-c6; do
  p=$(grep -oP 'predictions, mean NLL [0-9.]+, PPL \K[0-9.]+' $m-$t-$v.log 2>/dev/null || echo -); row="$row $p"; done
 printf "%-5s %-5s %10s %10s %10s %10s %10s\n" $row; done; done
