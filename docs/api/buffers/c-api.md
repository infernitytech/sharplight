# Buffer inventory: C API (Sharplight.Native) and bindings

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1518. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

No public C# members. Every C API result is one native allocation freed with `sharplight_free` (docs/c-api.md
"Strings, memory, ownership"). The follow-up removes the managed intermediate arrays and adds caller-supplied output buffers for large results.

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
<!-- inventory:end -->
