# #2449: device memory of hosted video generators, upscalers and segmenters

`TaskFootprintProbe` is #2446's FootprintProbe (`bench/s2446`) for the other graph-sized task kinds: it loads a model through the host's
`TaskModelLoader` on the first CUDA device and prints the host's estimate (`IPreparedModel.Requirements`), then after the load and after each
request this process's memory (nvidia-smi), the device's allocation tally (`UsedByUs`) and its peak (sampled every millisecond), the model's
compilations (`TaskModel.DeviceMemoryBytes`) and their peak, and the instance's `ResidentBytes`; the last line says whether the estimate is at or
above the peak.

```bash
dotnet build bench/s2449/TaskFootprintProbe -c Release
P=bench/s2449/TaskFootprintProbe/bin/Release/net11.0/TaskFootprintProbe.dll
dotnet $P video-generation ~/models/video/tiny-random-wan/t2v/diffusers [steps]   # one default-size video (2 steps by default)
dotnet $P image-upscaling ~/models/vision/realesrgan-x4plus/RealESRGAN_x4plus.pth  # a 1024² (tiled) and a 300² image
dotnet $P image-segmentation ~/models/vision/slm/sam2.1-hiera-tiny.slm             # encode + one point
dotnet $P image-segmentation-semantic ~/models/vision/oneformer-ade20k-swin-large  # semantic (+ panoptic, instance when universal)
PROBE_GRAPHS=1 ...   # also each component graph's estimate and the client factory's sum
```

Output of the #2449 runs: `bench/results/s2449/{video,vision}.txt`; report docs/benchmarks/2449.md.

#2469 added speech recognition (`PROBE_AUDIO`, default `~/models/audio/obama-45s.wav`; `PROBE_LANGUAGE`, default `en`), speech synthesis
(`PROBE_VOICE` / `PROBE_VOICE_TEXT` for voice-cloning models), depth estimation, object detection, OCR, image classification and embedding
requests, and `PROBE_COMPILE=1` (with `PROBE_GRAPHS=1`: each graph compiled alone, its size beside its estimate). Output: `bench/results/s2469/`,
report docs/benchmarks/2469.md.

#2512 re-measured both sets after the footprint change (granule once, split partials per graph): `bench/results/s2512/` (`run.sh` /
`est.sh` run the whole set), report docs/benchmarks/2512.md.
