# Buffer inventory: Hosting, AspNetCore, Extensions.AI, Hub and the model feed

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1517. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

## Serving layer (#1517)

The endpoints' per-request buffers are internal, so they have no rows; this is what they do (`ServerBuffers` in Sharplight.AspNetCore, pool =
the container's `BufferPool`, which `AddSharplightHosting` registers, `clearBuffersOnReturn`):

- **WAV answers** (`/v1/audio/speech`, `/v1/audio/conversation` with `response_format: wav`) are encoded straight into `HttpResponse.BodyWriter`
  through `IAudioFileEncoder.Encode(audio, IBufferWriter<byte>)`. The built-in WAV encoder's length is known up front, so the answer keeps its
  `Content-Length`; another registered encoder (`AddSharplightAudio()`) answers chunked.
- **Streamed PCM** (`/v1/audio/speech` with `pcm`) is converted from the float samples into the body writer's own memory, one flush per chunk.
- **Base64 in JSON** (spoken chat answers, streamed `delta.audio`, the conversation's JSON answer, live conversation deltas) goes through a
  pooled PCM / WAV buffer that is returned once the string exists. The model's own voice (`ChatSpokenAnswer`) is gathered in a
  `PooledBufferWriter<float>` instead of a `List<float>` and a copy.
- **Uploads** (`/v1/audio/transcriptions` / `translations`, `/v1/audio/conversation`, `/v1/audio/voices`) are read into a pooled buffer of the
  file's length (`IFormFile.Length`) and decoded from it, instead of a growing `MemoryStream`. Image uploads (`ImageRequestFields`) are read
  into one exact array (the image decoders take arrays).
- **JSON request bodies** (`HttpJson.ReadBodyAsync`, every JSON endpoint) are parsed with `JsonDocument.ParseAsync` over a size-limited view of
  the body: its buffer is pooled and returned when the document is disposed, where the old reader allocated an 80 KB read buffer, a growing
  `MemoryStream` and a copy of the body per request.
- **WebSocket sessions** (live transcription, live conversation) receive each message straight into a pooled `PooledBufferWriter<byte>`
  reused for the session, and send PCM from pooled buffers.
- Measured (`ServerBufferTests.One_speech_response_allocates_far_less_than_its_file`, TestServer, server + client + test host, fedora-blackwell,
  2026-12-04): one `/v1/audio/speech` response with a 3 s, 24 kHz WAV (144,044 B) allocates 21-26 KB, against 107-118 KB on main before #1517.

## Extensions.AI

MEAI's `DataContent` and `Embedding<float>` keep the memory they are given and have no `Dispose`, so the adapters hand them plain arrays:
copied from an owner result with `ToArray()` (`SharplightEmbeddingGenerator` #1515, `SharplightImageGenerator` #1514), or written once into an
exact array (`SharplightTextToSpeechClient`: `WavFile.EncodedLength` + `WavFile.Write`, no `MemoryStream` and copy). Inputs are not copied:
`ServingChatClient` passes a `DataContent`'s memory to `ImageData` / `AudioData` as it is (read during the call, MEAI's contents are immutable),
and the stb image decoder uses the content's own array when the data is a whole one.

## Public rows

Re-checked for #1517: the Hub and model-feed members stay **keep**. They are cold (manifests, signatures, header and range reads of a few
KB on a network-bound path); pooling them would add `Dispose` obligations to rare calls without a measurable gain.

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
| `FeedJson.Write(T)` | `byte[]` | keep | feed manifests, cold |
| `FeedSigningKey.Sign(ReadOnlySpan<byte>)` | `byte[]` | keep | 64-byte signature |
| `FeedSigningKey.SignDocument(ReadOnlySpan<byte>, string)` | `byte[]` | keep | signed document, cold |
| `HubClient.GetFilePrefixAsync(HubRepository, string, int, CancellationToken)` | `Task<byte[]>` | keep | small header reads (KBs), network-bound |
| `HubClient.GetFileRangeAsync(HubRepository, string, long, int, CancellationToken)` | `Task<byte[]>` | keep | small range reads, network-bound |
| `IFeedTransport.ReadAsync(string, long, CancellationToken)` | `Task<byte[]?>` | keep | feed manifests, cold |
| `VerifiedManifest.Bytes` | `ReadOnlyMemory<byte>` | keep | feed manifest, immutable |
| `VerifiedManifest.Signature` | `ReadOnlyMemory<byte>?` | keep | 64 bytes |
<!-- inventory:end -->
