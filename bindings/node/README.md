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
work with `await using` (`Symbol.asyncDispose`). Any number of requests may be sent to one model at once: it runs one per slot (an
independent session; one slot by default) and queues the rest in order.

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
`{ type: 'image', data | path, format?, detail?, maxTokens? }`, `{ type: 'audio', data | path | samples, sampleRate, channels }` (vision and omni models) and
`{ type: 'video', frames, fps, audio?, noAudio? }`: decoded frames (images, see "Images and vision") sampled the way the model expects them
(Qwen2.5-VL / Omni: 2 per second), optionally with the audio track; the package does not decode video files.
An image's token budget is its `detail` (`'auto'`, the default; `'low'`, a quick look of 256 tokens; `'high'`, the model's bound) or
`maxTokens` (the most tokens it becomes; larger images are scaled down; wins over `detail`). The model option `imageTokens` raises the
bound a vision model's encoder is compiled for (by default the model's own budget, at most 1,024), `defaultImageTokens` sets the budget
of images without either.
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

### Live transcription and speech conversations

```js
const live = await recognizer.transcribeLive({ language: 'en', onUpdate: (u) => console.log(u.kind, u.text) });
for await (const chunk of microphone()) {
  live.push({ samples: chunk, sampleRate: 48000, channels: 2 }); // any rate / channels; pushes run in order
}
console.log(await live.finish()); // the rest is transcribed, then the session is released

// Without onUpdate the updates go into the session: iterate them in another async function than the one that pushes.
const conversation = await omni.converse({ voice: 'Chelsie' }); // speech-to-speech (Moshi) or a chat model with its own voice
const reply = (async () => {
  for await (const event of conversation) {
    if (event.type === 'audio') speaker.write(event.samples); else process.stdout.write(event.text);
  }
})();
await conversation.push(await readWav('question.wav'));
await conversation.finish(); // a turn-based model answers now; the iteration ends when finish returned
await reply;
```

A model runs one live transcription / conversation at a time (a second start is `invalid_state`). Updates are `{ kind: 'partial' |
'final', text, startMs, endMs, receivedMs, language }`: the transcript is every final text followed by the latest partial text (`live.text`;
`live.finalText` is the confirmed part). Options: `prompt`, `translate`, `partials: false`, `updateIntervalMs`, `maxPendingAudioMs`,
`agreementPasses`; conversations take `seed`, `listenAfterMs` / `listenAfter: false`, `chunkFrames` and the sampling settings
(`audioTemperature`, `audioTopK`, `textTemperature`, ...). `cancel()` or the `signal` stops a session (`finish()` then rejects with
`"cancelled"`); an exception in `onUpdate` / `onText` / `onAudio` stops it too and is what `finish()` rejects with. Closing the model
cancels and finishes its session first.

### More text tasks and time series

```js
// Late interaction (ColBERT): one vector per token. Score with MaxSim: per query row the best dot product with any document row, summed.
const colbert = await engine.loadModel({ path: 'colbert.slm', task: 'multi-vector-embedding' });
const q = await colbert.embedMultiVector('where do cats sit?', { query: true });
const d = await colbert.embedMultiVector(['The cat sat on the mat.', 'Stock markets fell.'], { document: true });
d.texts[0].vectors; // Float32Array, rows * dimensions; d.offsets / d.vectors hold all texts
// { output: float32Array } or { output: (bytes, alignment) => typedArray } places the vectors in your memory (no copy).

// Learned sparse (SPLADE): ascending vocabulary indices and their weights.
const splade = await engine.loadModel({ path: 'splade.slm', task: 'sparse-embedding' });
(await splade.embedSparse('cats sit on mats', { maxEntries: 64 })).vectors[0]; // { indices, weights, tokenCount }

// Zero-shot classification: your own labels, best first (index = position in your list).
const nli = await engine.loadModel({ path: 'nli.slm', task: 'zero-shot-classification' });
(await nli.classifyZeroShot('The striker scored twice.', ['technology', 'sports'], { multiLabel: false })).texts[0].labels[0].label;

// Token classification (NER) and open-type entity extraction (GLiNER): start / end index the JavaScript string.
const ner = await engine.loadModel({ path: 'bert-base-NER.slm', task: 'token-classification' });
(await ner.classifyTokens('Angela Merkel visited Paris.')).texts[0].entities; // [{ label: 'PER', text, start, end, score, tokenIndex }, ...]
const gliner = await engine.loadModel({ path: 'gliner.slm', task: 'entity-extraction' });
await gliner.extractEntities('Apple is in Cupertino.', ['company', 'city'], { threshold: 0.4 });

// Decision models (task "span-scoring"): typed questions about a state, calibrated.
const decider = await engine.loadModel({ path: 'decision.gguf', task: 'span-scoring' });
const { answers } = await decider.decide('Ticket: the app crashes on start.', [
  { id: 'team', kind: 'choice', instructions: 'Which team owns it?', options: { mobile: 'The apps', billing: 'Invoices' } },
  { id: 'urgency', kind: 'score', instructions: 'How urgent is it?', options: ['not urgent', 'soon', 'now'] },
  { id: 'bug', kind: 'binary', instructions: 'Is it a bug report?' },
]);
answers[0].choice; answers[1].score; answers[2].probabilityTrue;
// scoreSpans(segments) is the raw form: prompt pieces as strings, [text, 'option'] or { text, role, kind }.

// Time series: one series or several, NaN = missing; quantiles per level.
const chronos = await engine.loadModel({ path: 'chronos-bolt-tiny.slm', task: 'time-series' });
const { forecasts } = await chronos.forecast(history, { horizon: 12, quantileLevels: [0.1, 0.5, 0.9] });
forecasts[0].mean; forecasts[0].quantiles[0]; // Float32Array(12) each
```

### Images and vision

Image arguments are `{ width, height, pixels, format = 'rgb', stride }` (`format`: `'rgb'`, `'rgba'`, `'bgra'`, `'gray'`; canvas
`ImageData` is `{ width, height, data }` in `'rgba'`; decode files with a library such as `sharp`). Image results have the same shape with
`pixels` a `Uint8Array`; depth maps, class maps and embeddings are typed arrays.

```js
const classifier = await engine.loadModel({ path: 'resnet-18.slm', task: 'image-classification' });
console.log((await classifier.classifyImage(image, { topK: 3 })).labels);

const detector = await engine.loadModel({ path: 'rtdetr-r18vd.slm', task: 'object-detection' });
const { objects } = await detector.detectObjects(image, { scoreThreshold: 0.3 });  // { label, score, box: [l, t, r, b], mask }

// Segment one image with several clicks: encode it once.
const sam = await engine.loadModel({ path: 'sam2.1-hiera-tiny.slm', task: 'image-segmentation' });
const encoded = await sam.encodeImage(image);
const { masks } = await encoded.segment({ points: [[160, 120], [10, 10, false]] }, { singleMask: true });
await encoded.close();

// Zero-shot classification and text-to-image search with SigLIP / CLIP.
const siglip = await engine.loadModel({ path: 'siglip-base-patch16-224.slm', task: 'image-embedding' });
await siglip.classifyImage(image, { candidates: ['a photo of a cat', 'a photo of a dog'] });

// Large results (depth maps, masks, embeddings) can land in your own memory: `output` is a typed array or a function (bytes, alignment).
const depth = await depthModel.estimateDepth(image, { output: new Float32Array(image.width * image.height) });
```

### Image, video and 3D generation

```js
const painter = await engine.loadModel({ path: 'flux.slm', task: 'image-generation' });
const { images, seed } = await painter.generateImage('a cat in a hat', {
  width: 512,
  height: 512,
  steps: 4,
  seed: 7,
  previewInterval: 1,
  onProgress: ({ phase, step, totalSteps, previews }) => console.log(phase, step, totalSteps, previews.length),
  signal: AbortSignal.timeout(120_000),
});
images[0]; // { width, height, format: 'rgb', stride, pixels: Uint8Array }

const video = await (await engine.loadModel({ path: 'cogvideo.slm', task: 'video-generation' })).generateVideo('a cat', { frames: 9 });
video.frames.length; video.audio; // audio: { samples, sampleRate, channels } or null

const mesh = await meshModel.generateMesh(photo, { glb: true });
fs.writeFileSync('object.glb', mesh.glb);
```

`enhanceVideo(frames)` (SeedVR2) restores and upscales frames or a generated video; `*GenerationInfo()` / `videoEnhancementInfo()` give a
model's defaults. Previews in `onProgress` are copies.

### Audio tasks

Audio arguments are `{ samples, sampleRate, channels? }` (`readWav` gives one); audio results have `samples` (a `Float32Array`),
`sampleRate`, `channels`, `frames`.

```js
const vad = await engine.loadModel({ path: 'silero.slm', task: 'voice-activity' });
const speech = await vad.detectVoice(await readWav('talk.wav'), { speechPadMs: 0 });
for (const { startMs, endMs, probability } of speech.segments) console.log(startMs, endMs, probability);
await using live = await vad.createVoiceActivityStream(16000); // live audio in pieces of any size
const probabilities = await live.push(piece); // the frames the piece completed; live.flush() at the end

const codec = await engine.loadModel({ path: 'encodec.slm', task: 'audio-codec' });
const codes = await codec.encodeAudio(await readWav('talk.wav'), { codebooks: 4 }); // { codes: Int32Array, codebooks, frames, scales, ... }
const target = new Float32Array(48000 * 30);
const decoded = await codec.decodeAudio(codes, { output: target }); // decoded.samples is a view of `target`

const generator = await engine.loadModel({ path: 'stable-audio.slm', task: 'audio-generation' });
const music = await generator.generateAudio('rain on a roof', {
  durationMs: 5000,
  seed: 5,
  onProgress: ({ fraction }) => console.log(`${Math.round(fraction * 100)}%`),
  signal: AbortSignal.timeout(120_000),
});
await writeWav('rain.wav', music);
```

`embedAudio` / `embedAudioText` (CLAP) and `classifyAudio(audio, labels)` (zero-shot tagging), `identifyLanguage(audio, { candidates, topK })`
(spoken language: `.language`, ranked `.languages`), `separateAudio` (Demucs stems) and
`generateMusic` (MusicGen, with `melody` and preview `onAudio`) work the same way.

### Output buffers

Calls with large results (embeddings, multi-vector embeddings, speech, audio, images, video, meshes, depth and segmentation maps) take
`output`: a typed array / `Buffer` / `ArrayBuffer` for one array (large enough and aligned), or a function `(bytes, alignment) =>
memory` called once per array. The engine writes the array straight there and the result's typed array is a view of it, e.g.
`embed(texts, { output: new Float32Array(texts.length * dimensions) })` or `synthesizeSpeech(text, { output: (bytes) => new
Float32Array(bytes / 4) })`. Without `output` the arrays land in fresh JavaScript memory without a copy either way.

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
- `bun build --compile app.js --outfile app` makes a working single executable: it embeds koffi's native module. Ship the library folder
  next to it (lookup step 3) or set `SHARPLIGHT_LIBRARY`. To build for another platform (`--target=bun-linux-x64`, ...) install that
  platform's koffi package first, e.g. `bun install --os=linux --cpu=x64`; otherwise the executable fails at start with "Cannot find the
  native Koffi module".
- Thread pools differ (see "Thread pool" below): `UV_THREADPOOL_SIZE` applies to Node only; Bun and Deno run the calls on pools of their
  own that did not hold up a further call with 24 requests running.
- The WAV helpers use `node:fs`, which both provide; the test suite runs under `bun test` and `deno test` as well.

## Errors, callbacks and threads

Every failure is a `SharplightError` with the C API's `status` (`invalid_argument`, `invalid_state`, `file`, `model_unsupported`,
`out_of_memory`, `device_lost`, `cancelled`, `internal`) and the library's message. A request on a model that is not loaded is
`invalid_state`; a request of another task (chat on an embedder) is `model_unsupported`.

The calls run on a worker pool (koffi's asynchronous calls: libuv's thread pool on Node); callbacks (`onText`, `onAudio`, `onProgress`, `onLog`) come on the
main thread, while the native thread that produced them waits. So keep callbacks short and never block the main thread (no
`Atomics.wait`, no synchronous loop waiting for a request) while requests run. An exception thrown in a request's callback is swallowed;
cancel through the `signal` instead (a live transcription's or conversation's callback exception stops the session instead, see above). Cancelling itself is synchronous and immediate.

**Thread pool (Node).** Each running call holds one pool thread until it returns, and the pool also serves Node's own `fs`, `dns`, `crypto` and
`zlib` work. Its default size is 4: four streaming answers would hold all of it, and further requests (and file reads) would wait. A
server sets `UV_THREADPOOL_SIZE` (up to 1024) to the requests it runs at once plus a few, in the environment that starts Node
(`UV_THREADPOOL_SIZE=64 node server.js`). The package does not change it.

A running call keeps the process alive until it returns, as any pending I/O does. `await engine.close()` cancels the engine's loads, waits
for the calls running on it and releases its models (docs/c-api.md, `sharplight_engine_destroy`).

The package covers the whole C API (`sharplight.h`).
