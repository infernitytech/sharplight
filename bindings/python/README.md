# Sharplight for Python

Python bindings of [Sharplight](https://github.com/infernitytech/sharplight), an inference engine for LLMs, speech recognition and
synthesis, embeddings, reranking, classification, vision, image / video / 3D generation, audio tasks and more, on CUDA, Vulkan, Metal and the CPU. The package calls Sharplight's C API (the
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
pip install "sharplight[numpy]"   # optional: numpy arrays for embeddings, audio, images and maps
pip install "sharplight[pillow]"  # optional: Pillow images in and out, image files other than PPM / PGM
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

An image part takes a token budget: `"detail"` (`"auto"`, the default; `"low"`, a quick look of 256 tokens; `"high"`, the model's bound)
or `"max_tokens"` (the most tokens the image becomes; larger images are scaled down; wins over `detail`), e.g.
`{"type": "image", "path": "page.png", "max_tokens": 512}`. `load_model(..., image_tokens=2048)` raises the bound a vision model's
encoder is compiled for (the model's own budget, at most 1,024, by default) and `default_image_tokens=` sets the budget of images
without either key.

`model.stream(...)` takes the same arguments and yields the text pieces as they are generated; `stream.result` is the whole
`ChatResult` afterwards. Leaving the loop early cancels the request. Any number of threads may call `chat` at once (the GIL is released
while the engine works); `slots` of them run at a time (one independent session each, one slot by default), the rest wait in order.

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

Embeddings and speech can be written straight into your own memory instead of a copy:
`embedder.embed(texts, out=numpy.empty((len(texts), dims), numpy.float32))`, or for sizes known only afterwards
`tts.synthesize_speech(text, out=lambda n: numpy.empty(n, numpy.float32))` (`speech.audio.samples` is then a view of that buffer).

## Live transcription and spoken conversations

```python
with asr.transcribe_live(language="en", on_update=lambda u: print(u.kind.name, u.text)) as live:
    for chunk in microphone_chunks():                   # float samples as they arrive, any rate / channel count
        live.push(chunk, 16000)
print(live.text)                                        # every final text + the latest partial text

omni = engine.load_model("Qwen2.5-Omni-3B.slm")          # a chat model with its own voice, or a "speech-to-speech" model (Moshi)
with omni.converse(voice="Chelsie", on_audio=play, on_text=lambda t: print(t.text, end="")) as conversation:
    conversation.push(sharplight.read_wav("question.wav"))
```

Without callbacks the updates / reply pieces are collected in the session: iterate it on another thread (it ends once `finish()`
returned) or call `poll()`.

## Video in chat

```python
frames = [...]                                          # decoded frames: numpy (h, w, 3) uint8 arrays or PIL images, ~2 per second
model.chat([{"role": "user", "content": [{"type": "video", "frames": frames, "fps": 2}, {"type": "text", "text": "What happens?"}]}])
```

## Retrieval, entities, decisions, time series

```python
colbert.embed_multi_vector(["a query"], query=True).max_sim(0, colbert.embed_multi_vector(docs, document=True), 0)
splade.embed_sparse(["cats"])[0].as_dict()               # {vocabulary id: weight}
nli.classify_zero_shot("The phone has a great camera.", ["technology", "sports"])[0].label
ner.classify_tokens("Angela Merkel visited Paris.")[0]   # Entity(label="PER", text="Angela Merkel", start=0, end=13, ...)
gliner.extract_entities("Tim Cook runs Apple.", ["person", "company"])[0]
decision.decide("Ticket: the app crashes on start.", [
    {"id": "team", "kind": "choice", "instructions": "Which team?", "options": {"mobile": "The apps", "billing": "Invoices"}},
    {"id": "urgency", "kind": "score", "instructions": "How urgent?", "options": ["not urgent", "soon", "now"]},
])["team"].choice
forecast = chronos.forecast(history, horizon=24, quantile_levels=[0.1, 0.5, 0.9])[0]
forecast.mean, forecast.quantile(0.9)
```

Entity offsets are character offsets into your Python string (`text[e.start:e.end] == e.text`).

## Images and vision

Image arguments take a `sharplight.Image`, a file path (PPM / PGM without any package, other formats through Pillow), a uint8 numpy
array `(height, width)` / `(height, width, 3 | 4)` or a Pillow image. Result images are `sharplight.Image` (RGB8 / RGBA8 / BGRA8 /
GRAY8, top row first): `image.to_numpy()`, `image.to_pil()`, `image.save("out.png")`, `image.tobytes()`.

```python
image = sharplight.Image.open("street.jpg")                # or Image(width, height, pixels, PixelFormat.RGB8), Image.from_numpy(a)

classifier = engine.load_model("resnet-18.slm", task="image-classification")
classifier.classify_image(image, top_k=3).label

clip = engine.load_model("siglip-base-patch16-224.slm", task="image-embedding")
clip.embed_images([image, other]).to_numpy()               # (2, dimensions), unit length
clip.embed_image_texts(["a red car"])                       # text-to-image search: dot product with the image embeddings
clip.classify_image(image, ["a photo of a cat", "a photo of a dog"]).label     # zero-shot

detector = engine.load_model("rtdetr-r18vd.slm", task="object-detection")
for o in detector.detect_objects(image, score_threshold=0.4):
    print(o.label, o.score, o.box)                         # (left, top, right, bottom); o.mask for instance segmentation models

depth = engine.load_model("depth-anything-v2-small.slm", task="depth-estimation").estimate_depth(image)
depth.to_numpy()                                           # (height, width) float32; depth.to_image() as a gray picture

sam = engine.load_model("sam2.1-hiera-tiny.slm", task="image-segmentation")
sam.segment_image(image, points=[(320, 240)]).mask         # GRAY8, 255 inside the object
with sam.encode_image(image) as encoded:                   # encode once, then each click is cheap
    encoded.segment([(320, 240), (100, 80, False)])        # (x, y[, positive]); or box=(left, top, right, bottom)

engine.load_model("segformer-b0-ade-512.slm", task="image-segmentation-semantic").segment_semantic(image).to_numpy()   # class map
engine.load_model("pp-ocrv5-mobile.slm", task="ocr").recognize_text(image).text
engine.load_model("real-esrgan-x4plus.slm", task="image-upscaling").upscale_image(image).image.save("big.png")
```

## Image, video and 3D generation

```python
flux = engine.load_model("flux-schnell.slm", task="image-generation")
flux.image_generation_info                                 # default size, steps, guidance, sampler, capabilities
result = flux.generate_image(
    "a lighthouse at dusk", width=1024, height=768, steps=4, seed=42, count=2,
    preview_interval=1, on_progress=lambda p: print(p.phase.name, p.step, p.total_steps, len(p.previews)),
)
result[0].save("lighthouse.png"); result.seed               # image i used seed + i
flux.generate_image("make it snow", image=photo, strength=0.6)              # image-to-image; + mask= for inpainting
flux.generate_image("a house", controls=[sharplight.ImageControl(image=edges, scale=0.8)])   # ControlNet

video = engine.load_model("wan2.1-t2v-1.3b.slm", task="video-generation").generate_video("a cat surfing", frames=33, seed=1)
video.frames, video.frames_per_second, video.audio, video.to_numpy()          # (frames, height, width, 3)
engine.load_model("seedvr2.slm", task="video-enhancement").enhance_video(video, scale=2)

mesh = engine.load_model("triposr.slm", task="3d-generation").generate_mesh("chair.png", resolution=256)
mesh.save_glb("chair.glb"); mesh.to_numpy()                 # (positions (vertices, 3), indices (triangles, 3))
```

Generations block the calling thread; `on_progress` runs on it. A `Cancellation`, or an exception raised in `on_progress`, stops them.

## Audio tasks

Audio arguments take an `Audio`, a WAV path, or float samples with `sample_rate` (and `channels`), like `transcribe`.

```python
vad = engine.load_model("silero-vad.slm", task="voice-activity")
[(s.start_ms, s.end_ms) for s in vad.detect_voice("meeting.wav")]
with vad.create_voice_activity_stream(16000) as stream:            # live audio in pieces of any size
    probabilities = stream.push(piece)                             # the frames the piece completed; .flush() at the end

clap = engine.load_model("clap-htsat-unfused.slm", task="audio-embedding")
clap.embed_audio("dog.wav"), clap.embed_audio_text(["a dog barking"])
clap.classify_audio("dog.wav", ["a dog barking", "a car horn", "rain"]).label

lid = engine.load_model("lang-id-voxlingua107-ecapa.slm", task="spoken-language-identification")
lid.identify_language("speech.wav").language                       # "en"; .languages: ranked LabelScore (label, score = probability)
lid.identify_language("speech.wav", candidates=["de-DE", "en-US"])  # restricted, reported in the candidates' spelling

stems = engine.load_model("htdemucs.slm", task="audio-separation").separate_audio("song.wav")
sharplight.write_wav("vocals.wav", stems["vocals"].audio)

codec = engine.load_model("encodec_24khz.slm", task="audio-codec")
codes = codec.encode_audio("speech.wav", codebooks=8)     # codes.to_numpy(): (codebooks, frames) int32
codec.decode_audio(codes).audio

music = engine.load_model("musicgen-small.slm", task="music-generation").generate_music("lo-fi beat", duration_ms=8000)
sound = engine.load_model("stable-audio.slm", task="audio-generation").generate_audio("rain on a tin roof", duration_ms=5000, steps=50)
sharplight.write_wav("rain.wav", sound.audio)
```

The large result arrays of these tasks (pixels, frames, samples, depth and class maps, embeddings, codes, meshes) are written by the engine straight into
Python buffers: the result's `memoryview` / `array` fields and `to_numpy()` views share that memory, no copies.

## Errors and cancellation

Failures raise `sharplight.SharplightError` subclasses: `InvalidArgumentError`, `InvalidStateError` (e.g. the model is not loaded),
`FileError`, `ModelUnsupportedError`, `OutOfMemoryError`, `DeviceLostError` (see `engine.restart_required()`), `CancelledError`.
A `sharplight.Cancellation` passed as `cancellation=` cancels loads and requests from any thread. An exception raised in a callback
(`progress`, `on_text`, `on_audio`, `on_update`, `on_progress`) cancels the call and is raised by it (by `finish()` for live sessions).

The full contract (threads, memory, devices) is the C API's: [docs/c-api.md](https://github.com/infernitytech/sharplight/blob/main/docs/c-api.md).
Sharplight is MIT licensed; the wheels contain Slang (Apache-2.0 with LLVM exception) and, on Linux x64 / Windows x64, NVIDIA's NVRTC
(CUDA EULA): see the wheel's license files.
