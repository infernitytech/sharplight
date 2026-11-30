cd ${1:-$WORK/out}
vs="cpu-c1024 cpuf32-c1024 vulkan-c1024 vulkan-c1 vulkan-c6 vulkan-c8 vulkan-c32 cuda-c1024 cuda-c1 cuda-c6"
echo model type $vs | column -t
for m in qwen smol; do for t in q8_0 q6_k q5_k q5_1 q5_0 q4_k q4_1 q4_0 f16 bf16; do
 row="$m $t"; for v in $vs; do
  p=$(grep -oP 'predictions, mean NLL [0-9.]+, PPL \K[0-9.]+' $m-$t-$v.log 2>/dev/null || echo -); row="$row $p"; done
 echo $row; done; done | column -t
