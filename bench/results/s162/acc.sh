#!/bin/bash
# Last-token logits of a ~300-token prompt: f32 activations vs int-dot with the expert GEMM off / on (#224).
CLI=${CLI:-samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll}
D=${D:-$HOME/scratch/i224/acc}; mkdir -p $D
PROMPT="$(python3 -c "print(' '.join(['The history of the printing press begins in the fifteenth century, when movable type changed how books were made and shared across Europe.']*12))")"
for m in "$HOME/models/gguf/GigaChat4-37B-A4B/cut/GigaChat4-37B-A4B-Q4_K_M-L0-3,7-E16.gguf" "$HOME/models/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf"; do
  b=$(basename "$m" .gguf)
  SHARPLIGHT_DISABLE_FEATURES=int_dot dotnet $CLI "$m" --cpu -n 1 --logits $D/$b-f32.bin -p "$PROMPT" > $D/$b-f32.txt 2>&1
  for isa in avx512vnni avx2 v128; do
    SHARPLIGHT_CPU_ISA=$isa SHARPLIGHT_CPU_INT_GEMM_MOE_MIN_ITEMS=1000000 dotnet $CLI "$m" --cpu -n 1 --logits $D/$b-$isa-moeoff.bin -p "$PROMPT" > $D/$b-$isa-moeoff.txt 2>&1
    SHARPLIGHT_CPU_ISA=$isa dotnet $CLI "$m" --cpu -n 1 --logits $D/$b-$isa-moe16.bin -p "$PROMPT" > $D/$b-$isa-moe16.txt 2>&1
  done
done
${PYTHON:-python3} - "$D" <<'PY'
import numpy as np, glob, os, sys
D=sys.argv[1]
for ref_path in sorted(glob.glob(f'{D}/*-f32.bin')):
    m=os.path.basename(ref_path)[:-8]
    ref=np.fromfile(ref_path,dtype=np.float32)
    for f in sorted(glob.glob(f'{D}/{m}-*-moe*.bin')):
        x=np.fromfile(f,dtype=np.float32)
        n=min(len(x),len(ref)); x=x[-n:]; r=ref[-n:]
        rel=np.sqrt(np.mean((x-r)**2))/np.sqrt(np.mean(r**2))
        print(os.path.basename(f), f'rel rms {rel:.2e}', 'argmax', int(x.argmax()), 'ref', int(r.argmax()))
PY
