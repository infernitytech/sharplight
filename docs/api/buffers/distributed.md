# Buffer inventory: Distributed protocol (Sharplight.Distributed)

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1516. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

No public buffer members. The internal `PayloadReader.Bytes` / `Rest` return `ReadOnlyMemory<byte>` views of a received
payload with an undocumented lifetime (borrowed), and payloads are built on growing arrays instead of `PooledBufferWriter<byte>`.

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
<!-- inventory:end -->
