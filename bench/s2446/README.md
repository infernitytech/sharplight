# #2446: device memory of hosted image generators

`FootprintProbe` loads an image-generation model through the host's `TaskModelLoader` on the first CUDA device and prints, after the load (clients
prepared) and after a 1- and a 4-image request at the native size: this process's memory (nvidia-smi), the device's used memory (cuMemGetInfo),
the device's own allocation tally (`DeviceMemoryInfo.UsedByUs`), the model's compilations (`TaskModel.DeviceMemoryBytes`) and the instance's
`ResidentBytes`, next to the estimate the host admits it with (`IPreparedModel.Requirements`).

```bash
dotnet build bench/s2446/FootprintProbe -c Release
dotnet bench/s2446/FootprintProbe/bin/Release/net11.0/FootprintProbe.dll ~/models/sd/gguf/sd_xl_turbo_1.0.q8_0.gguf [width height]
PROBE_HEADER=1 ...   # also times loading the definition without devices (the sizing load)
```

Output of the #2446 run: `bench/results/s2446/after.txt`; report docs/benchmarks/2446.md.
