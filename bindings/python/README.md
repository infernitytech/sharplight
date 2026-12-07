# Sharplight for Python

Python bindings of [Sharplight](https://github.com/infernitytech/sharplight), an inference engine for LLMs, speech recognition and
synthesis, embeddings, reranking, classification and more, on CUDA, Vulkan, Metal and the CPU. The package calls Sharplight's C API (the
NativeAOT library `Sharplight.Native`) through `ctypes`: no .NET runtime, no compiler and no other Python package is needed; the platform
wheels bundle the native library.

```python
import sharplight

with sharplight.Engine() as engine:
    model = engine.load_model("SmolLM2-135M-Instruct-Q8_0.gguf")        # device="auto": the best GPU, else the CPU
    print(model.chat("What is the capital of France?", max_tokens=64).text)

    for piece in model.stream([{"role": "system", "content": "You are terse."}, "Tell me a story."]):
        print(piece, end="", flush=True)
```

Models are GGUF files or Sharplight `.slm` packages (other formats: convert them once with the `sharplight convert` CLI).

## Install

```sh
pip install sharplight            # a platform wheel: linux x86-64 / arm64 (glibc 2.34+), macOS arm64 (14+), Windows x64 / arm64
pip install "sharplight[numpy]"   # optional: numpy arrays for embeddings and audio
```

Development against a local build of the C API (`docs/c-api.md` "Build and files" in the repository):

```sh
dotnet publish src/Sharplight.Native -c Release -r linux-x64 -o out
pip install -e bindings/python
export SHARPLIGHT_LIBRARY=$PWD/out        # the library file or its folder
```

The library is looked up in this order: `sharplight.load_library(path)`, `SHARPLIGHT_LIBRARY`, the copy in the wheel, the system's
library path.

## Engine, devices, models

```python
engine = sharplight.Engine(storage_root=None, providers=None)   # compiled kernels go to storage_root (default: the user cache folder)
engine.devices                       # [Device(id="cuda:0", provider="cuda", name=..., kind=DeviceKind.DISCRETE_GPU, total_memory=...), ...]
engine.select_device("gpu")          # "auto", "gpu", "cpu", "vulkan", "cuda:1", ...
engine.plan_fit("model.gguf", context_length=8192)       # Fit(verdict=FitVerdict.FITS, required_bytes=..., ...): does it fit? loads nothing
engine.precompile("model.gguf", device="vulkan:0")       # compile once, load fast later

model = engine.load_model(
    "model.gguf",
    task="chat",                     # or "speech-recognition", "text-embedding", "text-reranking", "text-classification", "speech-synthesis", ...
    device="auto",
    context_length=4096,
    slots=4,                         # requests served at once
    progress=lambda p: print(p.phase.name, p.completed, p.total),
)
model.info                           # ModelInfo(state=ModelState.LOADED, resident_bytes=..., device_id=...)
model.task_info                      # voices, labels, embedding dimensions, sample rates, ...
model.unload()
model.close()                        # or `with engine.load_model(...) as model:`
```

Log messages of the engine go to the `sharplight` logger of the `logging` module (or pass `on_log=`).

## Chat

```python
result = model.chat(
    [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hi!"}],
    max_tokens=256, temperature=0.7, top_p=0.9, seed=42, stop=["\n\n"],
)
result.text, result.finish_reason, result.prompt_tokens, result.generated_tokens, result.decode_ms

model.chat("Name a city.", json_schema={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})
model.chat("What's the weather in Paris?", tools=[{"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}])
model.chat([{"role": "user", "content": [{"type": "text", "text": "What is in this picture?"}, {"type": "image", "path": "cat.jpg"}]}])
model.chat("Think first: 17 * 23?", thinking=True).reasoning
```

`model.stream(...)` takes the same arguments and yields the text pieces as they are generated; `stream.result` is the whole
`ChatResult` afterwards. Leaving the loop early cancels the request. Any number of threads may call `chat` at once (the GIL is released
while the engine works); `slots` of them run together.

## Speech, embeddings, reranking, classification

```python
asr = engine.load_model("whisper-tiny-Q8_0.gguf", task="speech-recognition")
asr.transcribe("recording.wav").text                     # a WAV file, an Audio, or float samples (numpy, array('f'), list) + sample_rate

tts = engine.load_model("pocket-tts-english-f32.gguf", projector="mmproj-pocket-tts-english-f32.gguf", task="speech-synthesis")
speech = tts.synthesize_speech("Hello there.", voice=tts.task_info.voices[0], on_audio=lambda chunk: ...)
sharplight.write_wav("hello.wav", speech.audio)

embedder = engine.load_model("Qwen3-Embedding-0.6B-Q8_0.gguf", task="text-embedding")
vectors = embedder.embed(["first text", "second text"], query=True)
vectors[0], vectors.to_numpy()                           # (count, dimensions) float32

reranker = engine.load_model("Qwen3-Reranker-0.6B-Q8_0.gguf", task="text-reranking")
reranker.rerank("cats", ["The cat sat.", "Stocks fell."]).ranked()   # [(0, 0.98), (1, 0.03)]

classifier = engine.load_model("sentiment.slm", task="text-classification")
classifier.classify_text(["I love it", "I hate it"])[0].label
```

## Errors and cancellation

Failures raise `sharplight.SharplightError` subclasses: `InvalidArgumentError`, `InvalidStateError` (e.g. the model is not loaded),
`FileError`, `ModelUnsupportedError`, `OutOfMemoryError`, `DeviceLostError` (see `engine.restart_required()`), `CancelledError`.
A `sharplight.Cancellation` passed as `cancellation=` cancels loads and requests from any thread. An exception raised in a callback
(`progress`, `on_text`, `on_audio`) cancels the call and is raised by it.

The full contract (threads, memory, devices) is the C API's: [docs/c-api.md](https://github.com/infernitytech/sharplight/blob/main/docs/c-api.md).
Sharplight is MIT licensed; the wheels contain Slang (Apache-2.0 with LLVM exception) and, on Linux x64 / Windows x64, NVIDIA's NVRTC
(CUDA EULA): see the wheel's license files.
