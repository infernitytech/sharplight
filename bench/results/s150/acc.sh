#!/bin/bash
# Last-token logits of a ~300-token prompt: f32 activations vs int-dot + f32 GEMM vs int GEMM, per tier.
CLI=/home/bglueck/.multiclaude/workspaces/sharplight~multi/slot-1/sharplight/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll
D=~/scratch/i80/acc; mkdir -p $D
PROMPT="$(python3 -c "print(' '.join(['The history of the printing press begins in the fifteenth century, when movable type changed how books were made and shared across Europe.']*12))")"
for m in Qwen3-0.6B-Q8_0 Llama-3.2-1B-Instruct-Q4_K_M; do
  SHARPLIGHT_DISABLE_FEATURES=int_dot dotnet $CLI ~/models/gguf/$m.gguf --cpu --logits $D/$m-f32.bin -p "$PROMPT" > $D/$m-f32.txt 2>&1
  for isa in avx512vnni avx2 v128; do
    SHARPLIGHT_CPU_ISA=$isa SHARPLIGHT_CPU_INT_GEMM=0 dotnet $CLI ~/models/gguf/$m.gguf --cpu --logits $D/$m-$isa-gemm0.bin -p "$PROMPT" > $D/$m-$isa-gemm0.txt 2>&1
    SHARPLIGHT_CPU_ISA=$isa dotnet $CLI ~/models/gguf/$m.gguf --cpu --logits $D/$m-$isa-gemm1.bin -p "$PROMPT" > $D/$m-$isa-gemm1.txt 2>&1
  done
done
python3 - <<'PY'
import numpy as np, glob, os
D=os.path.expanduser('~/scratch/i80/acc')
for m in ['Qwen3-0.6B-Q8_0','Llama-3.2-1B-Instruct-Q4_K_M']:
    ref=np.fromfile(f'{D}/{m}-f32.bin',dtype=np.float32)
    for f in sorted(glob.glob(f'{D}/{m}-*-gemm*.bin')):
        x=np.fromfile(f,dtype=np.float32)
        rel=np.sqrt(np.mean((x-ref)**2))/np.sqrt(np.mean(ref**2))
        print(os.path.basename(f), f'rel rms {rel:.2e}', 'argmax', int(x.argmax()), 'ref', int(ref.argmax()))
PY
