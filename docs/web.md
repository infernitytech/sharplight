# Sharplight in the browser

`samples/Sharplight.WebSample` (#2126) runs a chat model in a web page: the engine — `Sharplight.Core`, the CPU provider and the GGUF
importer, unchanged — on .NET's Mono WebAssembly runtime in a web worker, the model downloaded once and kept in the browser's storage,
the answer streamed token by token. Nothing leaves the browser after the download. How the WebAssembly build itself works, what the CPU
provider gets there and its speed: [native-aot.md, "WebAssembly"](native-aot.md#webassembly).

## Run it

```bash
dotnet workload install wasm-tools                                   # once; no root needed for a user-level SDK
dotnet publish samples/Sharplight.WebSample -c Release               # interpreter: ~1.5 min, 17 MB of _framework
dotnet publish samples/Sharplight.WebSample -c Release -p:RunAOTCompilation=true   # ahead of time to WebAssembly: ~3 min, ~4x faster
python3 -m http.server -d samples/Sharplight.WebSample/bin/Release/net11.0/publish/wwwroot 8080
```

Open `http://localhost:8080/`. The page loads SmolLM2-135M-Instruct Q8_0 (145 MB) from Hugging Face by default; any GGUF chat model
URL works (the server must allow CORS, as Hugging Face does), and so does a GGUF file picked from the computer. `?model=<url>` preselects a
URL, `?autoload=1` loads it at once, `?context=<tokens>` sets the context length (default 2048). Serve over HTTPS or from `localhost`:
the origin private file system and Cache Storage exist only in secure contexts.

The project is not in `Sharplight.slnx` (the workload is not part of the normal build). CI (`ci.yml`, step "Browser sample") runs
`samples/Sharplight.WebSample/test/run.sh MODEL`: it publishes the sample, fails on warnings and runs `test/browser-test.py` in
headless Chromium (Playwright) — load, an answer that names Paris streamed while the page keeps rendering frames, a follow-up that reuses
the first turn's KV cache (its time to first token does not grow with the history), Stop after the first tokens, and a reload that takes
the model from storage without a second download.

## How it is put together

| Piece | What it does |
|---|---|
| `wwwroot/index.html`, `main.js` | The page: model URL / file, chat, Stop. Only renders; sends messages to the worker. |
| `wwwroot/worker.js` | A module web worker: starts the runtime (`dotnet.create()`), downloads and caches the model, places it in linear memory, calls the JavaScript API, posts tokens back. |
| `WebChat.cs` | The JavaScript API: `[JSExport]` `AllocateModel`, `LoadAsync`, `ChatAsync`, `Stop`, `Unload`; `[JSImport] onToken` (module `sharplight-web`). |

The worker registers the import and calls the exports:

```js
const api = await dotnet.create();
api.setModuleImports('sharplight-web', { onToken: text => postMessage({ type: 'token', text }) });
const { WebChat } = (await api.getAssemblyExports(api.getConfig().mainAssemblyName)).Sharplight.WebSample;
const info = JSON.parse(await WebChat.LoadAsync('/models/model.gguf', 2048));   // name, device, chat template, load time
const stats = JSON.parse(await WebChat.ChatAsync(JSON.stringify(messages), 256, 0.7));   // tokens arrive through onToken
// stats: promptTokens, cachedTokens (reused from earlier turns), tokens, firstTokenMs, decodeTokensPerSecond, stopped
```

`LoadAsync` builds the same container as any host, with only what exists in the browser:
`AddSharplightTasks().AddGgufImporter().AddSharplightArchitectures().AddCpuProvider().AddTextGenerator(...)` — not `AddSharplight()`, whose
Vulkan, Metal, audio and video registrations load native libraries (the text generator is only how the container loads the `LlmModel`;
it compiles nothing until its first request, and the sample never sends it one). The chat runs on the open engine like any multi-turn host:
`model.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = 1 })` with a `ModelService` on top, which renders the conversation
through the model's chat template, parses reasoning and tool calls, and submits it. `ChatAsync` streams the answer's text (and a reasoning
model's reasoning) through `onToken`.

**Multi-turn without re-prefill (#2140).** The engine's session keeps its KV cache between requests, and a prompt that extends what the
session holds only feeds the new part: every turn prefills its own message and the template's markup, not the conversation again
(`cachedTokens` in the stats; a stopped answer continues the same way). On threaded hosts each session of the sequential engine runs on its
own thread; single-threaded WebAssembly cannot start one, so on browser-wasm and WASI (`BackgroundCompute.YieldsToEventLoop`) the engine
runs each session's loop as an async work item instead, which takes one step (a prefill chunk or a decode step) and then waits for a timer.
The test's conversation with SmolLM2-135M on the interpreter (headless Chromium on a Ryzen 9 7950X): the first question, 37 prompt tokens,
waits 2.1 s for its first token; the follow-up, 63 tokens of which 44 come from the first turn, 1.4 s (prefilling all 63 again took
~3.6 s at the same rate); the third turn, 89 tokens with 70 reused, 1.4 s.

**The UI thread stays free.** The runtime runs in the worker, so a load or a decode step never blocks the page (the test counts the
frames the page renders while the model answers: ~50 per second). Inside the worker everything shares one thread: on WebAssembly,
`BackgroundCompute.StreamAsync` (the streaming of every task client) waits for a timer after each item, so the token reaches the page at
once and the worker's own messages (Stop) run between steps — without it, queued work items run back to back and the whole answer
arrived in one piece at the end. The sequential engine's event-loop sessions do the same between their steps. Stop cancels between tokens
and between prefill chunks (of the decoder's step size, usually the whole prompt of a small turn).

**The model download.** In the worker, `fetch` streams the GGUF into the origin private file system (OPFS, through a sync access handle;
a `<name>.size` marker written after the last byte tells a complete file from an interrupted download). Without OPFS the worker falls back
to Cache Storage, and outside secure contexts to a download on every visit. *Remove from storage* deletes the cached file. The page asks for
persistent storage (`navigator.storage.persist()`) so the browser does not evict the model under storage pressure.

## Memory

A model is loaded into the WebAssembly module's linear memory, and the importer reads its weights where they are (no copies per tensor),
so the model's size bounds what fits:

- **wasm32 addresses at most 4 GiB.** The prebuilt .NET runtime (`dotnet.native.wasm`) declares a 2 GiB maximum. The sample relinks the
  runtime with Emscripten (`WasmBuildNative=true`, `EmccMaximumHeapSize=4294967296`, about a minute longer per publish) to get the full
  4 GiB; `-p:SHARPLIGHT_WASM_MAX_HEAP=0` keeps the prebuilt runtime and its 2 GiB. The worker refuses files above 3.75 GiB; in practice
  the model, the KV cache (`?context=`), the compute buffers and the runtime (~40 MB) must fit together — about 3 GB of GGUF, e.g. a 3-4 B
  model at Q4 / Q5 or a 1.5 B model at Q8_0. Memory64 (wasm64) would lift the limit but .NET's WebAssembly runtime has no wasm64 target.
- **Browsers may give less.** A tab's memory is limited by the browser and the device (mobile browsers often fail to grow a module
  beyond 1-2 GB); a failed growth is an out-of-memory error from the load.
- **One copy.** `MappedFile` (the importers' memory mapping, `MemoryMappedFile`) works on browser-wasm through Emscripten's `mmap`
  emulation: there is no real mmap, and its in-memory file system (MEMFS) allocates fresh linear memory and copies the file into it —
  unless the mapping is shared and the file's contents already are a view of linear memory, in which case it returns that address. The
  worker uses that: `WebChat.AllocateModel` reserves the file's size, the bytes are copied there in 16 MB chunks straight from OPFS (or
  the stream), and a MEMFS file node gets the region as its contents (a getter, because growing the memory replaces the buffer). The
  importer's mapping is then the region itself. SmolLM2-135M Q8_0 (138 MiB) with a 512-token context needs 199 MiB of WebAssembly memory
  in total. A plain `FS.writeFile` of the model (as `tools/wasm-check`'s Node host does) costs the model twice: once in a JavaScript
  array (MEMFS keeps file contents outside linear memory) and once as the mapping's copy inside it.
- `MappedWeightSource` (safetensors / ONNX external data) sits on the same `MappedFile`, so it behaves the same. There is no lazy,
  disk-backed paging of weights in the browser: every byte of the file is in linear memory before the load starts.

## Speed

SmolLM2-135M-Instruct Q8_0, "What is the capital of France?" (37 prompt tokens), headless Chromium on an EPYC 7543 (9031898e6dc8), one
thread, 512-token context:

| build | prefill | decode | load |
|---|---|---|---|
| interpreter (17 MB of `_framework`) | 6-7 tok/s (first token after 5.4-6.4 s) | 1.4-1.6 tok/s | 1.3 s |
| Mono AOT, `-p:RunAOTCompilation=true` (56 MB) | 27 tok/s (first token after 1.3-1.4 s) | 5.6-6.8 tok/s | 0.8 s |

The CPU tier there is `v128` (SIMD128): no packed int8 dot products (#2124) and one thread (#2125); WebGPU is #2093.
