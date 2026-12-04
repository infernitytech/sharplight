# Buffer ownership in the public API (#1505)

Who owns a buffer that a public member returns or exposes, and how long it stays valid, is part of its signature. These are the rules.
`python3 tools/check-buffer-ownership.py` (CI "Style checks") holds every public member of `src/` to them. Every member whose type
contains a numeric array (`float[]`, `byte[]`, `int[]`, `Half[]`, …, also `float[][]` or `IReadOnlyList<float[]>`), `Memory<T>`,
`ReadOnlyMemory<T>`, `Span<T>` or `ReadOnlySpan<T>` needs a row with its class in its area's inventory ([buffers/](buffers/)).

## Classes

| Class | When | Shape |
| --- | --- | --- |
| **owner** | The method allocates the result, or a result type holds large data it produced (audio, images, embeddings, maps, meshes, frames). | Return `PooledBuffer<T>` (or a result type that is `IDisposable` and owns pooled buffers). The caller disposes it. |
| **caller-buffer** | A hot path where the caller can supply the memory. | `int Xxx(…, Span<T> destination)` / `bool TryXxx(…, Span<T> destination, out int written)` plus a size query (`GetXxxLength(…)`). For output of unknown size (encoders, streams of tokens, audio, bytes), use `void Xxx(…, IBufferWriter<T> destination)`. |
| **borrowed** | A view of memory something else owns: engine buffers, a result's own data, a vocabulary. | `ReadOnlySpan<T>` / `ReadOnlyMemory<T>`. The XML doc says how long the view is valid ("until the next `Step`", "while the result is not disposed"). A debug-only guard catches use after invalidation where it costs nothing in Release. |
| **keep** | The data is tiny (shapes, a few indices, signatures, per-step schedules) or on a cold path (load-time vocabulary, calibration, feed manifests). | A plain array is fine. The inventory note says why. |
| **input** | Data the caller hands in: request / option properties (`PromptTokens`, `InitialNoise`, `TimeSeriesColumn.Values`). | `ReadOnlyMemory<T>` the caller owns. The engine reads it during the call and does not keep it afterwards. |

## Types (Sharplight.Core, namespace `Sharplight`)

- **`PooledBuffer<T> : IMemoryOwner<T>`** has an exact `Length` (the rented array may be longer), `Span`, `Memory`, `ToArray()` and
  `IsDisposed`. `Dispose()` returns the array to its pool and is idempotent. Afterwards `Span` and `Memory` throw, and views taken
  earlier must not be used. A buffer that is never disposed is simply collected, so leaking one costs only the pooling benefit.
  `PooledBuffer<T>.FromArray(array)` wraps an array that comes from no pool.
- **`BufferPool`** is the one pool abstraction: `Rent<T>(length)`, `RentCopy<T>(span)`, and protected `RentArray` / `ReturnArray` to override.
  `BufferPool.Shared` is an `ArrayBufferPool` over `ArrayPool<T>.Shared`. Set `ArrayBufferPool.ClearOnReturn` to wipe returned arrays.
  Derive from it for pinned arrays (GPU uploads) or for bounded or instrumented pools.
- **`PooledBufferWriter<T> : IBufferWriter<T>`** grows through a pool and is the destination of the `IBufferWriter<T>` overloads when
  the caller has no writer of its own. `DetachBuffer()` hands over what was written as a `PooledBuffer<T>` without copying it.
- **Choosing the pool:** per model, `TaskLoadOptions.BufferPool` (read through `TaskModel.BufferPool`). For services that have no model
  (audio file encoders, codecs, the HTTP endpoints' per-request buffers), register a `BufferPool` singleton in the container. Without either,
  `BufferPool.Shared` is used. The pool is an object, not a setting, so there is no CLI or Studio switch for it. The one hosting switch
  (#1517) is `clearBuffersOnReturn` (`SharplightHostingOptions.ClearBuffersOnReturn`): `AddSharplightHosting` registers `BufferPool.Shared`, or
  an `ArrayBufferPool { ClearOnReturn = true }` with it, unless the application registered its own, and passes that pool to every hosted
  model's `TaskLoadOptions.BufferPool`.

Rented contents are undefined, so a producer writes the whole `Length` before handing the buffer out.

## Rules for new and converted APIs

1. Allocate result buffers from the configured pool (`model.BufferPool.Rent<T>(n)`), never with `new T[n]`. A failure between renting
   and returning disposes the buffer (`try` / `catch { buffer.Dispose(); throw; }`).
2. An owner result that wraps another owner disposes it from its own `Dispose`. Callers write `using var result = await client.XxxAsync(…)`.
3. Keep an array-returning convenience only for the **keep** class. Callers that need an array call `ToArray()` on the owner, as Studio
   does for its run history (`AudioFileEncoderExtensions.EncodeToArray`).
4. Every conversion is an API break: run `tools/api-compat/suppress.sh` and add an old → new entry in `docs/migration.d/<issue>.md`,
   then update the callers in sharplight-server and Studio in the same issue branch.
5. Tests: one test per area checks that results go back to the pool on `Dispose`. Pass `tests/Shared/CountingBufferPool.cs` (it counts
   outstanding arrays and fails on double returns) where the pool is configured. Add an allocation check of the area's hottest path
   (`GC.GetAllocatedBytesForCurrentThread`, as in `PooledBufferTests.Pooled_wav_encoding_allocates_only_the_owner`).
6. When a member leaves the scan (it now returns an owner type), delete its inventory row. When a new member enters it, add a row with
   its class (`tools/check-buffer-ownership.py --update` adds new members as `?` and drops stale rows, then classify by hand).

## Template (#1505): voice activity and audio file encoding

- `IVoiceActivityDetector.GetProbabilitiesAsync` returns `Task<PooledBuffer<float>>`, rented from the model's pool. `DetectAsync`, the
  warm-up and the C API dispose it themselves.
- `IAudioFileEncoder.Encode(audio, options)` returns `PooledBuffer<byte>`. The new `Encode(audio, IBufferWriter<byte>, options)` appends
  to the caller's writer. The WAV writer encodes straight into the destination span (`WavFile.EncodedLength` / `Write(Span<byte>, …)`),
  so the MemoryStream and the data copy are gone. Encoding a 1 s, 24 kHz WAV answer now allocates only the owner object (40 B per call, fedora-ws,
  `PooledBufferTests.Pooled_wav_encoding_allocates_only_the_owner`), where an array result allocates the 48 KB file (48,112 B) (and before #1505 also allocated a growing MemoryStream and a copy of the sample data).

## Inventory

One file per area. Each holds that area's rows and names the follow-up issue that converts it:

| Area | File |
| --- | --- |
| Core LLM serving, tokenizers | [buffers/llm.md](buffers/llm.md) |
| Speech / audio | [buffers/speech-audio.md](buffers/speech-audio.md) |
| Vision / image / video / 3D | [buffers/vision-image.md](buffers/vision-image.md) |
| Embeddings, classification, scoring, time series | [buffers/embeddings.md](buffers/embeddings.md) |
| Distributed protocol | [buffers/distributed.md](buffers/distributed.md) |
| Hosting, AspNetCore, Extensions.AI, Hub, model feed | [buffers/hosting.md](buffers/hosting.md) |
| C API and bindings | [buffers/c-api.md](buffers/c-api.md) |
| Runtime, graph, models, packages, importers, providers | [buffers/runtime.md](buffers/runtime.md) |

The scan covers public members of public types only. Internal views with the same problem are listed in prose in their area's file
(`IBatchDecoder.Step` / `HiddenStates`; `PayloadReader.Bytes` / `Rest`, borrowed until the received frame is disposed since #1516).
