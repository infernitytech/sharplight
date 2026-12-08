# Buffer inventory: Runtime, graph, models, packages, importers and providers

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1519. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

The `PooledBuffer<T>` / `PooledBufferWriter<T>` rows are the owner types' own views (borrowed by definition).

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
| `ArtifactSet.Entries` | `IReadOnlyDictionary<string, ReadOnlyMemory<byte>>` | keep | compiled kernels, immutable, cold path |
| `BashkitExecution.Stdout` | `ReadOnlyMemory<byte>` | borrowed | The result's own copy of the script's stdout, valid as long as the result; bounded by the shell's output limit (`BashkitLimits.MaxOutputBytes`) or the capture limit. Large output: `ExecuteStreamingAsync` hands out bashkit's chunks as borrowed spans. Sharplight.Bashkit does not reference Core, so no `PooledBuffer<T>` (#2258) |
| `BashkitShell.ReadFile(string)` | `byte[]` | keep | Convenience for small sandbox files (tool results); the caller-buffer form is `ReadFile(string, IBufferWriter<byte>)`, which copies bashkit's buffer once into the caller's writer (#2258) |
| `CodeSet.Entries` | `IReadOnlyDictionary<string, ReadOnlyMemory<byte>>` | keep | compiled kernels, immutable, cold path |
| `CompiledModel.OutputShape(string, RunParameters)` | `long[]` | keep | shape (rank-sized) |
| `DflashDraftHead.TargetLayers(ModelSource)` | `int[]` | keep | a few layer indices |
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
| `RobotActionOptions.InitialNoise` | `ReadOnlyMemory<float>` | input | flow-matching start noise, read during the call |
| `RobotActionResult.Action(int)` | `ReadOnlySpan<float>` | borrowed | a view of the result's `Actions` |
| `RobotActionResult.Actions` | `float[]` | keep | one action or chunk (7 to a few hundred values) |
| `RobotActionResult.NormalizedActions` | `float[]` | keep | same size as `Actions` |
| `RobotActionResult.Tokens` | `int[]` | keep | one token per action value |
| `RobotObservation.State` | `ReadOnlyMemory<float>` | input | robot state, read during the call |
| `Shape.Resolve(IReadOnlyDictionary<string, long>?)` | `long[]` | keep | shape (rank-sized) |
| `TaskModel.ReadAttachment(string, string)` | `byte[]` | keep | package attachment read once at load (voices, vocabularies) |
| `Value.ConstantData` | `byte[]?` | keep | graph constant owned by the graph (immutable, built once) |
| `WeightInfo.InputOrder` | `int[]?` | keep | tiny permutation |
<!-- inventory:end -->

## Decisions (#1519)

- **`WeightInfo.ReadAll()` is gone.** `WeightInfo.Read(Span<byte>)` (caller-buffer, length = the source's `ByteLength`) copies the tensor into
  the caller's memory; `WeightInfo.ReadPooled(BufferPool?)` returns it as a `PooledBuffer<byte>` (owner, `BufferPool.Shared` by default).
  Importers and converters read the tensor they re-lay out, decode or parse into a pooled buffer, so a derived weight allocates only its
  result: `TransposeRowBlocks` of a 1 MiB tensor 1,048,800 B per production instead of ~2.1 MB (`WeightReadTests`). A producer whose array
  *is* the derived weight's bytes (modified in place and returned to `WeightInfo.Derived`) reads into a new array (internal `ReadArray()`).
- **The `keep` rows stay public.** Each type has a user-facing role, none is engine plumbing only: `ArtifactSet` / `CodeSet` are the
  precompilation artifacts of `ModelPackage.Save`, `PackageTools.AddArtifacts` and `CompilationArtifacts.Export`; `MatMulInputStatistics`
  is set through `DeviceOptions.MatMulInputStatistics` (calibration, used by the model feed's tool outside the engine);
  `ImportanceMatrixFile` / `ImportanceMatrixMapping` load llama.cpp imatrix files for `PackageQuantizeOptions.Importance`;
  `OnnxOutputLayout` is what a caller of a raw ONNX graph applies to outputs listed under `OnnxGraphAdapter.OutputLayoutsProperty`;
  `DisentangledAttention` names the `disentangled_index` attribute of the documented `Attention` op (`StandardOps`) for graph builders.
  Their arrays are shapes, permutations, calibration tables or immutable compiled kernels.
- **No pinned pool.** GPU weight uploads never stage through managed arrays: `WeightCopier.CopyChunk` reads mapped weights and derived weights
  straight into the provider's staging memory (CUDA's page-locked `cuMemHostAlloc` slots, Vulkan's mapped host-visible staging buffers,
  Metal's buffer contents). The one managed temporary is the repack chunk (rented from `ArrayPool<byte>.Shared`, fixed for the repack), which
  a GC-pinned array would not make DMA-capable either (pinning is not page-locking). With nothing to replace there is no gain to measure, so the
  `BufferPool` over pinned arrays is left out; a future upload path that does stage managed arrays should use page-locked native memory instead.
