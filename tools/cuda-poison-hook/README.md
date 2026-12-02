# CUDA poison hook (#756)

Gives a running process a sticky CUDA error (illegal address, 700) on demand, to check device-loss handling
(#668 / #690 / #744) end to end in `sharplight serve` without changing the engine. It is a `DOTNET_STARTUP_HOOKS`
assembly: once the trigger file exists, it launches a kernel that stores through address 0 in the primary
context of `CUDA_POISON_ORDINAL` (default 0), the context the engine uses. Linux only.

```sh
dotnet build tools/cuda-poison-hook -c Release -o /tmp/poison-hook
DOTNET_STARTUP_HOOKS=/tmp/poison-hook/CudaPoisonHook.dll CUDA_POISON_TRIGGER=/tmp/poison.now \
  samples/Sharplight.Cli/bin/Release/net11.0/sharplight serve ~/models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf \
  --provider cuda --restart-exit-code 75 --listen http://127.0.0.1:18756 --ctx 512 --slots 2 &
# after "Serving ...": one good request, then
touch /tmp/poison.now        # stderr: "[poison] cuda:0 primary context poisoned, cuCtxSynchronize = 700"
```

Expected (RTX PRO 4500, driver supporting CUDA 13.2, 2026-12-02): the next request answers 503 `device_lost`
(`Retry-After: 2`). The one after it reloads the model, which fails with "restart the process" (503
`device_lost`). From then on `/health/live`, `/health/ready` and `/health` answer 503 `restart_required`,
and `/metrics` reports `sharplight_restart_required 1`. The process exits with 75 about 3 s after the
reload failed.
