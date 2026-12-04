# Buffer inventory: Speech and audio (`Tasks/Audio`, `Tasks/Speech`, Sharplight.Audio)

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1513. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

Converted in #1505 (the template): `IVoiceActivityDetector.GetProbabilitiesAsync` → `Task<PooledBuffer<float>>`,
`IAudioFileEncoder.Encode` → `PooledBuffer<byte>` plus `Encode(audio, IBufferWriter<byte>, options)`.

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
| `AudioBuffer.Samples` | `ReadOnlyMemory<float>` | owner | `AudioBuffer` (results of TTS / codecs / separation / generation, decoded files) becomes an `IDisposable` owner of pooled samples; inputs built from caller arrays keep working (no pool) |
| `AudioEmbeddingResult.Embedding` | `ReadOnlyMemory<float>` | owner | pooled embedding; the result becomes `IDisposable` |
| `CodecCodes.Codebook(int)` | `ReadOnlySpan<int>` | borrowed | view of `Values`; valid while the codes are |
| `CodecCodes.Scales` | `ReadOnlyMemory<float>` | owner | pooled with `Values` |
| `CodecCodes.Values` | `ReadOnlyMemory<int>` | owner | pooled codes; `CodecCodes` becomes `IDisposable` |
| `VoiceTensor.Data` | `ReadOnlyMemory<byte>` | keep | voice embedding, small, loaded once |
| `VoiceTensor.ToFloats()` | `float[]` | keep | voice embedding, small |
| `VoiceTensor.ToInts()` | `int[]` | keep | voice tokens, small |
<!-- inventory:end -->
