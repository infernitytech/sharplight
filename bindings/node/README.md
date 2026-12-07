# Sharplight for JavaScript (Node.js, Bun, Deno)

JavaScript bindings of [Sharplight](https://github.com/infernitytech/sharplight), an inference engine for LLMs, speech recognition and
synthesis, embeddings, reranking, classification and more, on CUDA, Vulkan, Metal and the CPU. The package calls Sharplight's C API, the
NativeAOT library `Sharplight.Native`, through [koffi](https://koffi.dev): no .NET runtime, no compiler and no native build step are needed.
Every call that does work returns a promise and runs off the main thread, so a server keeps serving while models load and answer.

```js
import { Engine } from 'sharplight';

const engine = await Engine.create();
const model = await engine.loadModel('SmolLM2-135M-Instruct-Q8_0.gguf'); // device "auto": the best GPU, else the CPU
console.log((await model.chat('What is the capital of France?', { maxTokens: 64 })).text);

for await (const piece of model.stream([{ role: 'system', content: 'You are terse.' }, 'Tell me a story.'])) {
  process.stdout.write(piece);
}
await engine.close();
```

Models are GGUF files or Sharplight `.slm` packages (other formats: convert them once with the `sharplight convert` CLI). Node.js 20 or
later, Bun or Deno 2 (see "Bun and Deno"), ES modules (`import`), 64-bit Linux, macOS and Windows; TypeScript types are included.

## The library

`npm install sharplight` brings the library along: npm installs the one package of `@sharplight/native-linux-x64`, `-linux-arm64`
(glibc 2.34 or later), `-darwin-arm64` (macOS 14 or later), `-win32-x64` and `-win32-arm64` that matches the machine (optional
dependencies with `os` / `cpu` fields, as koffi does it). Each holds the C API package's `lib/` folder: the library, Slang and, on x86-64,
NVRTC. The package looks for the library in this order:

1. `loadLibrary(path)` (the file or its folder), called before anything else;
2. `SHARPLIGHT_LIBRARY` (the file or its folder);
3. the folder of the running executable (`node`, `bun`, `deno`, or an executable `deno compile` made), then the folder of the main
   script;
4. the platform package (`PLATFORM_PACKAGE`, resolved from the `sharplight` package's folder);
5. the system's search path (`LD_LIBRARY_PATH`, `DYLD_LIBRARY_PATH`, `PATH`).

`libraryPath()` tells which one was loaded. Installs without optional dependencies (`npm install --omit=optional`, `--no-optional`) and
other platforms (Alpine / musl, Android, 32-bit) get no platform package: there the library comes from a C API package (the release asset
`sharplight-c-<version>-<rid>`, its `lib/` folder), the `Sharplight.Native` NuGet package (`runtimes/<rid>/native/`), or a build:

```sh
dotnet publish src/Sharplight.Native -c Release -r linux-x64 -o out    # linux-arm64, osx-arm64, win-x64, win-arm64
export SHARPLIGHT_LIBRARY=$PWD/out
node bindings/node/examples/chat.js model.gguf cpu
```

Ship the whole folder (Slang and, on x86-64, NVRTC next to the library compile GPU kernels; docs/c-api.md "Build and files"). The package
checks the library's ABI when it loads it (`abi_mismatch` for another one).

## Engine, devices, models

```js
import { Engine } from 'sharplight';

const engine = await Engine.create({
  storageRoot: '/var/cache/myapp/sharplight', // compiled kernels; default: sharplight/node in the user cache folder (SHARPLIGHT_NODE_STORAGE)
  providers: ['cuda', 'cpu'],                 // default: all
  logLevel: 'warning',                        // default "info"; without onLog the engine writes to stderr
  onLog: (level, category, message) => console.error(level, category, message),
});
await engine.devices();                       // [{ id: 'cuda:0', provider: 'cuda', kind: 'discrete_gpu', totalMemory, freeMemory, ... }, ...]
await engine.selectDevice('gpu');             // "auto", "gpu", "cpu", "vulkan", "cuda:1", ...
const options = { path: 'model.gguf', device: 'auto', contextLength: 8192, slots: 4 };
await engine.planFit(options);                // { verdict: 'fits', requiredBytes, ... }: does it fit? loads nothing
await engine.precompile(options);             // compile once, load fast later

const model = await engine.loadModel({
  ...options,
  task: 'chat',                               // or "speech-recognition", "text-embedding", "text-reranking", "text-classification", "speech-synthesis"
  onProgress: (p) => console.log(p.phase, p.completed, p.total),
  signal: AbortSignal.timeout(60_000),
});
await model.info();                           // { state: 'loaded', residentBytes, deviceId, ... }
await model.taskInfo();                       // voices, labels, embedding dimensions, sample rate, ...
await model.unload();
await model.close();                          // engine.close() closes the engine's models too
```

`engine.createModel(options)` creates a model without loading it (`model.load({ onProgress, signal })` later). Engines and models also
work with `await using` (`Symbol.asyncDispose`). Any number of requests may run on one model at once: the model batches them over its slots.

## Chat

```js
const result = await model.chat(
  [{ role: 'system', content: 'You are a helpful assistant.' }, { role: 'user', content: 'Hi!' }],
  { maxTokens: 256, temperature: 0.7, topP: 0.9, seed: 42, stop: ['\n\n'] },
);
result.text, result.finishReason, result.promptTokens, result.generatedTokens, result.decodeMs;

await model.chat('Name a city.', { jsonSchema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } });
const weather = { name: 'weather', description: 'The weather in a city', parameters: { type: 'object', properties: { city: { type: 'string' } } } };
(await model.chat("What's the weather in Paris?", { tools: [weather] })).toolCalls; // [{ id, name: 'weather', arguments: '{"city":"Paris"}' }]
await model.chat([{ role: 'user', content: [{ type: 'text', text: 'What is in this picture?' }, { type: 'image', path: 'cat.jpg' }] }]);
(await model.chat('Think first: 17 * 23?', { thinking: true })).reasoning;
await model.warmUp([{ role: 'system', content: longSystemPrompt }]); // prefill a shared prefix
```

A plain string is one user message, and so is a string in the message list. Message content is a string or a list of parts: text,
`{ type: 'image', data | path, format? }` and `{ type: 'audio', data | path | samples, sampleRate, channels }` (vision and omni models).
Replay tool calls with `{ role: 'assistant', toolCalls: [{ id, name, arguments }] }` and `{ role: 'tool', toolCallId, content }`. Other
options: `topK`, `minP`, `repetitionPenalty`, `presencePenalty`, `frequencyPenalty`, `logitBias` (`{ tokenId: bias }`), `timeoutMs`,
`jsonObject`, `schemaHint: false`, `toolChoice` (`'auto'`, `'none'`, `'required'`, `{ name }`), `onAudio` / `voice` (a spoken answer from
models with their own voice).

Streaming: `onText: (piece) => ...` gets the pieces as they are generated; `model.stream(messages, options)` is an async iterable of them,
`stream.result` the whole result. Leaving the loop early (`break`, `return`, an exception) cancels the request.

Cancellation: pass an `AbortSignal` as `signal` to a load, precompile, chat or task; aborting ends the call soon with a `SharplightError`
whose `status` is `"cancelled"` and whose `name` is `"AbortError"`.

## Tasks

```js
import { readWav, writeWav } from 'sharplight';

const audio = await readWav('jfk.wav');      // PCM 8 / 16 / 24 / 32-bit or float WAV → { samples: Float32Array, sampleRate, channels }
(await recognizer.transcribe(audio, { language: 'en' })).text;         // also segments with times
(await embedder.embed(['first text', 'second text'], { query: true })).embeddings[0];   // Float32Array
(await reranker.rerank('cats', ['The cat sat.', 'Stocks fell.'])).ranking;             // document indices, best first
(await classifier.classifyText(['I love it.'], { topK: 1 })).texts[0].labels[0];       // { label, score, ... }
const speech = await tts.synthesizeSpeech('Hello there.', { voice: (await tts.taskInfo()).voices[0], onAudio: (chunk) => {} });
await writeWav('hello.wav', speech);
```

## Bun and Deno

The same package runs unchanged on [Bun](https://bun.sh) and [Deno](https://deno.com) 2: both load koffi's prebuilt Node-API module.

```sh
bun add sharplight                 # Bun: then `bun app.js` / `bun app.ts`
deno add npm:sharplight            # Deno: or import from 'npm:sharplight' directly
deno run --allow-ffi --allow-env --allow-read --allow-sys app.js
```

Deno needs `--allow-ffi` (loading koffi and the library), `--allow-env` (`SHARPLIGHT_LIBRARY`), `--allow-read` (the library lookup) and
`--allow-sys` (the home folder for the default storage root; or pass `storageRoot`); `writeWav` needs `--allow-write`. Native code is not sandboxed: with `--allow-ffi` the
library reads models and writes its cache whatever the other flags say. Deno reads the types through `index.js`'s `@ts-self-types`.

- `bun install` reports a blocked postinstall of koffi: that is fine, koffi's binaries come from its platform packages, not that script.
- `deno compile` makes a working single executable; ship the library folder next to it (lookup step 3) or set `SHARPLIGHT_LIBRARY`.
- `bun build --compile` does not embed koffi's native module yet: build with `--external koffi` and keep a `node_modules` with koffi in
  the working folder, or run the script with `bun`.
- Thread pools differ (see "Thread pool" below): `UV_THREADPOOL_SIZE` applies to Node only; Bun and Deno run the calls on pools of their
  own that did not hold up a further call with 24 requests running.
- The WAV helpers use `node:fs`, which both provide; the test suite runs under `bun test` and `deno test` as well.

## Errors, callbacks and threads

Every failure is a `SharplightError` with the C API's `status` (`invalid_argument`, `invalid_state`, `file`, `model_unsupported`,
`out_of_memory`, `device_lost`, `cancelled`, `internal`) and the library's message. A request on a model that is not loaded is
`invalid_state`; a request of another task (chat on an embedder) is `model_unsupported`.

The calls run on a worker pool (koffi's asynchronous calls: libuv's thread pool on Node); callbacks (`onText`, `onAudio`, `onProgress`, `onLog`) come on the
main thread, while the native thread that produced them waits. So keep callbacks short and never block the main thread (no
`Atomics.wait`, no synchronous loop waiting for a request) while requests run. An exception thrown in a callback is swallowed; cancel
through the `signal` instead. Cancelling itself is synchronous and immediate.

**Thread pool (Node).** Each running call holds one pool thread until it returns, and the pool also serves Node's own `fs`, `dns`, `crypto` and
`zlib` work. Its default size is 4: four streaming answers would hold all of it, and further requests (and file reads) would wait. A
server sets `UV_THREADPOOL_SIZE` (up to 1024) to the requests it runs at once plus a few, in the environment that starts Node
(`UV_THREADPOOL_SIZE=64 node server.js`). The package does not change it.

A running call keeps the process alive until it returns, as any pending I/O does. `await engine.close()` cancels the engine's loads, waits
for the calls running on it and releases its models (docs/c-api.md, `sharplight_engine_destroy`).

Not wrapped yet: live transcription and speech conversations, video chat parts, output allocators, the other text tasks (multi-vector /
sparse embeddings, zero-shot, token classification, entities, span scoring, decisions), time series, audio tasks, vision, image / video /
3D generation.
