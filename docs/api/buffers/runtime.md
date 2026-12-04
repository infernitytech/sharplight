# Buffer inventory: Runtime, graph, models, packages, importers and providers

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1519. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

The `PooledBuffer<T>` / `PooledBufferWriter<T>` rows are the owner types' own views (borrowed by definition).

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
| `ArtifactSet.Entries` | `IReadOnlyDictionary<string, ReadOnlyMemory<byte>>` | keep | compiled kernels, immutable, cold path |
| `CodeSet.Entries` | `IReadOnlyDictionary<string, ReadOnlyMemory<byte>>` | keep | compiled kernels, immutable, cold path |
| `CompiledModel.OutputShape(string, RunParameters)` | `long[]` | keep | shape (rank-sized) |
| `DisentangledAttention.Index(Node)` | `long[]?` | keep | graph construction, a handful of shape values |
| `ImportanceMatrixFile.Load(string)` | `IReadOnlyDictionary<string, float[]>` | keep | quantization tooling, cold |
| `ImportanceMatrixMapping.Canonical` | `IReadOnlyDictionary<string, float[]>` | keep | quantization tooling, cold |
| `MatMulInputStatistics.Entry.Counts` | `long[]` | keep | calibration statistics, cold |
| `MatMulInputStatistics.Entry.Importance()` | `float[]` | keep | calibration statistics, cold |
| `MatMulInputStatistics.Entry.SumSquares` | `float[]` | keep | calibration statistics, cold |
| `MatMulInputStatistics.Entry.Sums` | `float[]` | keep | calibration statistics, cold |
| `ModelInspectionSource.Files` | `IReadOnlyDictionary<string, ReadOnlyMemory<byte>>` | input | caller-supplied file contents |
| `OnnxImportOptions.ConstantInputs` | `IDictionary<string, double[]>` | input | caller-supplied constants |
| `OnnxImportOptions.ImageSizes` | `IDictionary<string, long[]>` | input | caller-supplied shapes |
| `OnnxImportOptions.InputShapes` | `IDictionary<string, long[]>` | input | caller-supplied shapes |
| `OnnxOutputLayout.OnnxShape(ReadOnlySpan<long>)` | `long[]` | keep | shape (rank-sized) |
| `OnnxOutputLayout.OnnxShape(ReadOnlySpan<long>, IReadOnlyDictionary<string, long>)` | `long[]` | keep | shape (rank-sized) |
| `PackageQuantizeOptions.Importance` | `IReadOnlyDictionary<string, float[]>?` | input | caller-supplied importance matrix |
| `PooledBuffer.Memory` | `Memory<T>` | borrowed | the owner's own elements; valid until `Dispose` |
| `PooledBuffer.Span` | `Span<T>` | borrowed | the owner's own elements; valid until `Dispose` |
| `PooledBufferWriter.GetMemory(int)` | `Memory<T>` | borrowed | `IBufferWriter<T>` contract |
| `PooledBufferWriter.GetSpan(int)` | `Span<T>` | borrowed | `IBufferWriter<T>` contract |
| `PooledBufferWriter.WrittenMemory` | `ReadOnlyMemory<T>` | borrowed | valid until the next write / `DetachBuffer` / `Dispose` |
| `PooledBufferWriter.WrittenSpan` | `ReadOnlySpan<T>` | borrowed | valid until the next write / `DetachBuffer` / `Dispose` |
| `Shape.Resolve(IReadOnlyDictionary<string, long>?)` | `long[]` | keep | shape (rank-sized) |
| `TaskModel.ReadAttachment(string, string)` | `byte[]` | keep | package attachment read once at load (voices, vocabularies) |
| `Value.ConstantData` | `byte[]?` | keep | graph constant owned by the graph (immutable, built once) |
| `WeightInfo.InputOrder` | `int[]?` | keep | tiny permutation |
| `WeightInfo.ReadAll()` | `byte[]` | caller-buffer | whole tensor read at import: add `Read(Span<byte>)` (size = `ByteLength`) or an owner from the import's pool |
<!-- inventory:end -->
