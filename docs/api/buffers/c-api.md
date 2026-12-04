# Buffer inventory: C API (Sharplight.Native) and bindings

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1518. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

No public C# members. Every C API result is one native allocation freed with `sharplight_free` (docs/c-api.md
"Strings, memory, ownership").

Converted in #1518:

- **Caller-supplied output (host allocator).** The options of every large-output function end with `const sharplight_output_allocator
  *output` (docs/c-api.md "Output buffers"): speech, music, audio generation, codec decode, separation, image / video generation, video
  enhancement, text / audio / image embeddings, multi-vector embeddings and the vision functions (depth, masks, semantic maps, upscaling).
  The large arrays go into the host's memory; the struct and small arrays stay in the `sharplight_free` block. An allocator was chosen over
  `_into(buffer, capacity, *written)` functions because most of these sizes are known only after the model ran.
- **No managed intermediate copies in the writers.** `NativeBlock.ReserveOutput` / `At` give the writers the destination (block or host
  memory) and they copy from the engine's results once: streamed speech piece by piece (no concatenated `float[]`), masks as gray pixels
  (no `byte[]` per mask). Since #1531 the mesh options have `output` too and the GLB is written in place (`MeshFiles.GlbLayout`: size first,
  then `Write(Span<byte>)`; no `MemoryStream`), and `sharplight_model_embed` on pooled models lets `ITextEmbedder.EmbedIntoAsync` write the
  vectors into the reserved matrix (no copy at all; per-token models keep the copy).
- **Pooled per-call inputs.** One-shot recordings (transcribe, voice activity, audio embedding / classification, separation, codec encode) are
  copied into a `PooledBuffer<float>` of `NativeBuffers.Pool` and disposed when the call has written its result (`NativeRecording`). Pushes to
  live transcriptions / conversations, melodies and voice references stay arrays: the engine keeps them beyond the call.
- **Owner results of the other areas** (voice activity probabilities since #1505; `AudioBuffer`, `RgbImage`, embedding results and the other
  result types as #1512-#1515 make them `IDisposable`) are disposed at their acquisition sites in `Exports.*.cs` / `NativeGeneration.cs`
  after the writer copied them.
- **Ownership per out parameter** is stated above each type in `sharplight.h`; `tools/c-api-check/check-ownership.py` checks it.
- Tests: `tests/Sharplight.Native.Tests` (`NativeBufferTests`): host allocator placement and refusal, recording copies of six exports back to a
  `CountingBufferPool`, and the managed allocations of the speech writer (10 s at 24 kHz, 960,000 B of samples: 872 B per streamed call,
  466 B whole, against more than 960 KB on main where the pieces were concatenated into one array first).

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
<!-- inventory:end -->
