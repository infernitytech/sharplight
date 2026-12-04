# Buffer inventory: Speech and audio (`Tasks/Audio`, `Tasks/Speech`, Sharplight.Audio)

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1513. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

Converted in #1505 (the template): `IVoiceActivityDetector.GetProbabilitiesAsync` → `Task<PooledBuffer<float>>`,
`IAudioFileEncoder.Encode` → `PooledBuffer<byte>` plus `Encode(audio, IBufferWriter<byte>, options)`.

Converted in #1513: `AudioBuffer`, `CodecCodes` and `AudioEmbeddingResult` are `IDisposable` owners when built over a `PooledBuffer<T>`
(engine results: synthesis, every streamed chunk, codecs, separation stems, music / audio generation, embeddings, decoded files,
speech-to-speech answers, `ToMono` / `Resample` / `ConvertTo`), rented from the model's `TaskLoadOptions.BufferPool` (file decoders: the
registered `BufferPool`). Built over caller memory they own nothing and `Dispose` is a no-op. The records carrying audio
(`SpeechSynthesisResult`, `SeparatedStem`, `AudioGenerationResult` / `Update`, `SpeechConversationResult` / `Update`) dispose it.
Their `Samples` / `Values` / `Scales` / `Embedding` are now borrowed views of the owner.

**Streaming:** each chunk of `ISpeechSynthesizer.SynthesizeStreamingAsync`, `ChatSpokenAnswer.ReadAudioAsync` and
`ISpeechConversation.RespondStreamingAsync` is its own owner. No buffer is reused across chunks, because consumers keep chunks (to
concatenate them, or to queue them for playback) and a recycled buffer would be overwritten under them. The consumer disposes each chunk.

**Conversions:** `ToMono` / `Resample` / `ConvertTo` always return a new object, so `using var input = audio.ConvertTo(16000, 1)` is always
right: pooled samples when something changed, otherwise a non-owning view of the source.

Internal hot paths pooled in #1513: resampling (`AudioResampler`, span and pooled overloads), mono mixing, live-transcription pieces
(one rented buffer per received piece, returned once appended; `LiveTranscriptionState.PendingSamples` is a span), the scratch and padded
signals of the mel / fbank / chroma front ends, WAV decoding (straight into the rented samples) and native file decoding
(`PooledBufferWriter<float>`). Still allocated per call: the `AudioFeatures` output (an exact-length array the encoder uploads) and
Causal live's embedding rows, which the decoder keeps.

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
| `AudioBuffer.Samples` | `ReadOnlyMemory<float>` | borrowed | view of the buffer's samples: valid until `Dispose` for pooled audio (then throws), always for audio over caller memory |
| `AudioEmbeddingResult.Embedding` | `ReadOnlyMemory<float>` | borrowed | view of the result's pooled vector, valid until `Dispose` |
| `CodecCodes.Codebook(int)` | `ReadOnlySpan<int>` | borrowed | view of `Values`; valid while the codes are |
| `CodecCodes.Scales` | `ReadOnlyMemory<float>` | borrowed | view of the codes' pooled scales, valid until `Dispose` |
| `CodecCodes.Values` | `ReadOnlyMemory<int>` | borrowed | view of the codes' pooled values, valid until `Dispose` |
| `VoiceTensor.Data` | `ReadOnlyMemory<byte>` | keep | voice embedding, small, loaded once |
| `VoiceTensor.ToFloats()` | `float[]` | keep | voice embedding, small |
| `VoiceTensor.ToInts()` | `int[]` | keep | voice tokens, small |
<!-- inventory:end -->
