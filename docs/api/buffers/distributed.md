# Buffer inventory: Distributed protocol (Sharplight.Distributed)

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1516. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

No public buffer members. `TcpSegmentTransportOptions.BufferPool` (also used by the RDMA transport through
`RdmaSegmentTransportOptions.Bootstrap`) picks the pool of the segment connections; null is `BufferPool.Shared`.

Internal ownership (#1516):

- **Received frames are owners.** `ISegmentConnection.Receive` (TCP and RDMA) rents the payload from the connection's `Pool` and returns a
  `Frame` that holds it (`Frame.Owner`). Whoever consumes the message disposes the frame: the worker's reader thread for heartbeats and
  questions, a lane after it ran the request, the coordinator's reader for errors and unmatched replies, the caller of
  `WorkerConnection.Call` / the waiter of `Request` for replies. RDMA receive slots (`IRdmaQueuePair.ReceiveSlot`) stay borrowed spans that
  are copied into the rented payload before the slot is posted again.
- **`PayloadReader.Bytes` / `Rest` are borrowed** views of the payload, valid until the message buffer is released (the frame is
  disposed). Callers that keep data longer: `RemoteCompiledSegment` keeps the last execution's output views together with the reply's
  frame and disposes the frame at the next `Execute` or at `Dispose`; the worker's peer receiver hands the frame's buffer to the
  `PeerMailbox` (no copy) and the consuming execution disposes the `MailboxValue`; the mailbox disposes values it drops (earlier
  executions, unknown or unregistered tags). Statistics read the execution times out of the reply on the reader thread
  (`WorkerReply.WorkerMs` / `WaitMs`), never from a payload another thread may have released. `ReadGraph` reads the compile / support
  blob in place before the frame is released.
- **Payloads are built on `PooledBufferWriter<byte>`.** `PayloadWriter` is `IDisposable` over a writer from the connection's pool.
  One-off messages are `using`; the coordinator's execution writer and each lane's reply writer (`Reused`) are kept and cleared per
  message and returned when the segment / lane ends. Encoded inputs (`RemoteCompiledSegment.SetInput`), forwarded outputs (one rented
  buffer per output and execution; a consumer on the same worker takes it over) and the lane's widening scratch are rented as well.
- Cold paths keep plain arrays / streams: the `SegmentCodec` blob of a compilation or support question (`MemoryStream`).
- Allocation of one segment step (`BufferOwnershipTests.OneSegmentStepAllocatesNoPayloadArrays`: Execute with a 2,304-byte activation,
  ExecuteReply with a 2,304-byte output, both received and read, loopback TCP, one thread; fedora-ws): 184 B per step (two frame owners,
  two readers), 4,904 B before #1516 (a payload-sized array per received frame).

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
<!-- inventory:end -->
