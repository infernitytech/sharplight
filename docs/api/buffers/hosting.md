# Buffer inventory: Hosting, AspNetCore, Extensions.AI, Hub and the model feed

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1517. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

AspNetCore's spoken answers already encode into a `PooledBuffer<byte>` (`ServerAudioFiles.Wav`, #1505). Writing them straight to
`HttpResponse.BodyWriter` through the `IBufferWriter<byte>` overloads is the next step.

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
