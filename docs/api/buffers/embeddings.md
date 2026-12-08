# Buffer inventory: Embeddings, classification, scoring and time series

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1515. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

Converted in #1515:

- `TextEmbeddingResult` is an `IDisposable` owner of one block rented from the model's pool (`TaskModel.BufferPool`) that holds every
  vector of the batch back to back; `Embeddings` are borrowed views of it (reading a row after `Dispose` throws). `PackedBatchRunner`
  reads each forward pass's output rows straight into that block (no per-sequence arrays, no per-pass output array; media rows and
  masks of visual batches come from `ArrayPool<float>.Shared`). A `Dimensions` cut goes through one pooled scratch block.
- Caller-buffer: `ITextEmbedder.EmbedIntoAsync(texts, Memory<float> destination, options)` writes `texts.Count x d` floats into the
  caller's memory (vector-DB ingestion); the built-in embedder runs the passes straight into it. The interface's default implementation
  copies from `EmbedAsync`, so other implementations need nothing new.
- `MultiVectorEmbedding` is `IDisposable` and owns a pooled buffer when the engine made it (`MultiVectorEmbedding(PooledBuffer<float>, …)`);
  `MultiVectorEmbeddingResult.Dispose` disposes every embedding. The constructor over `ReadOnlyMemory<float>` stays for caller memory.
- `Sharplight.Extensions.AI` wraps rows in MEAI `Embedding<float>`, which outlives the call, so `SharplightEmbeddingGenerator` copies the
  rows into one GC array they share and disposes the engine result. The AspNetCore `/v1/embeddings` and `/v1/multi-vector` endpoints
  build the JSON from the pooled result and then dispose it; the C API copies into its native block and disposes it; Studio's search
  index keeps GC copies (`LateInteractionSearchEncoder.Keep`).
- Allocation (`EmbeddingBufferOwnershipTests.Batch_embed_allocates_no_vectors`, ettin-encoder-32m on the CPU, 64 texts x 384, 9031898e6dc8):
  beyond the forward passes and tokenization the pooled path allocates ~0 B (-80 B, measurement noise), the old `float[][]` path 101,504 B
  (the 98,304 B of vectors plus one output array per pass). The forward passes themselves allocate 7.1 MB per call on the CPU provider
  (not a result buffer; tracked separately).

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
| `BioContactMap.Probabilities` | `ReadOnlyMemory<float>` | borrowed | view of the map's pooled buffer (`BioContactMap` is the `IDisposable` owner); valid until `Dispose`, throws afterwards |
| `BioContactMap.Row(int)` | `ReadOnlySpan<float>` | borrowed | view of `Probabilities`, valid until `Dispose` |
| `BioSequenceEmbedding.Residues` | `ReadOnlyMemory<float>` | borrowed | view of the embedding's pooled buffer (`BioSequenceEmbedding` is the `IDisposable` owner, disposed with its `BioSequenceEmbeddingResult`); valid until `Dispose`, throws afterwards |
| `BioSequenceEmbedding.Vector` | `ReadOnlyMemory<float>` | borrowed | view of the embedding's pooled buffer; valid until `Dispose`, throws afterwards |
| `BioSequencePrediction.LogProbabilities` | `ReadOnlyMemory<float>` | borrowed | view of the prediction's pooled buffer (`BioSequencePrediction` is the `IDisposable` owner); valid until `Dispose`, throws afterwards |
| `BioSequencePrediction.Position(int)` | `ReadOnlySpan<float>` | borrowed | view of `LogProbabilities`, valid until `Dispose` |
| `MultiVectorEmbedding.Values` | `ReadOnlyMemory<float>` | borrowed | view of the embedding's pooled token vectors (`MultiVectorEmbedding` is the `IDisposable` owner, disposed with its `MultiVectorEmbeddingResult`); valid until `Dispose`, throws afterwards |
| `MultiVectorEmbedding.Vector(int)` | `ReadOnlySpan<float>` | borrowed | view of `Values`, valid until `Dispose` |
| `ProteinStructure.AtomMask` | `ReadOnlyMemory<float>` | borrowed | view of the structure's pooled buffer (`ProteinStructure` is the `IDisposable` owner); valid until `Dispose`, throws afterwards |
| `ProteinStructure.AtomPlddt` | `ReadOnlyMemory<float>` | borrowed | view of the structure's pooled buffer (`ProteinStructure` is the `IDisposable` owner); valid until `Dispose`, throws afterwards |
| `ProteinStructure.AtomPositions` | `ReadOnlyMemory<float>` | borrowed | view of the structure's pooled buffer (`ProteinStructure` is the `IDisposable` owner); valid until `Dispose`, throws afterwards |
| `ProteinStructure.PredictedAlignedError` | `ReadOnlyMemory<float>` | borrowed | view of the structure's pooled buffer (`ProteinStructure` is the `IDisposable` owner); valid until `Dispose`, throws afterwards |
| `SpanScoringResult.Probabilities()` | `float[]` | keep | one value per candidate span, small |
| `SparseVector.Indices` | `ReadOnlyMemory<int>` | keep | sparse (tens to hundreds of entries) |
| `SparseVector.Values` | `ReadOnlyMemory<float>` | keep | sparse (tens to hundreds of entries) |
| `TextEmbeddingResult.Embeddings` | `IReadOnlyList<ReadOnlyMemory<float>>` | borrowed | views of the result's pooled block (the `IDisposable` `TextEmbeddingResult` owns it); valid until `Dispose`, reading a row afterwards throws. Callers that keep vectors copy (`ToArray()`; Extensions.AI copies into one GC array for MEAI `Embedding<float>`) or use `ITextEmbedder.EmbedIntoAsync` with their own buffer |
| `TimeSeriesColumn.Values` | `ReadOnlyMemory<float>` | input | caller-supplied series |
| `TimeSeriesCovariate.Future` | `ReadOnlyMemory<float>` | input | caller-supplied series |
| `TimeSeriesCovariate.History` | `ReadOnlyMemory<float>` | input | caller-supplied series |
| `TimeSeriesForecastRequest.Targets` | `IReadOnlyList<ReadOnlyMemory<float>>` | input | caller-supplied series |
<!-- inventory:end -->
