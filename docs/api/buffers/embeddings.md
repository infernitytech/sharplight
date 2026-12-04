# Buffer inventory: Embeddings, classification, scoring and time series

Rules and classes: [../buffers.md](../buffers.md). Conversion: #1515. Generated rows: `python3 tools/check-buffer-ownership.py --update`
keeps the class and note of each row, adds new public members as `?` and drops members that left the scan.

`Sharplight.Extensions.AI` wraps `TextEmbeddingResult` rows in MEAI `Embedding<float>`, which needs GC memory: once the result is
an owner, the adapter copies.

<!-- inventory:begin -->
| Member | Type | Class | Note |
| --- | --- | --- | --- |
| `MultiVectorEmbedding.Values` | `ReadOnlyMemory<float>` | owner | pooled token vectors; `MultiVectorEmbedding` becomes `IDisposable` |
| `MultiVectorEmbedding.Vector(int)` | `ReadOnlySpan<float>` | borrowed | view of `Values` |
| `SpanScoringResult.Probabilities()` | `float[]` | keep | one value per candidate span, small |
| `SparseVector.Indices` | `ReadOnlyMemory<int>` | keep | sparse (tens to hundreds of entries) |
| `SparseVector.Values` | `ReadOnlyMemory<float>` | keep | sparse (tens to hundreds of entries) |
| `TextEmbeddingResult.Embeddings` | `IReadOnlyList<ReadOnlyMemory<float>>` | owner | one pooled block for the batch; the result becomes `IDisposable`, the rows stay `ReadOnlyMemory` views of it. The MEAI `Embedding<float>` (Extensions.AI) needs GC memory: copy there, or keep the result alive |
| `TimeSeriesColumn.Values` | `ReadOnlyMemory<float>` | input | caller-supplied series |
| `TimeSeriesCovariate.Future` | `ReadOnlyMemory<float>` | input | caller-supplied series |
| `TimeSeriesCovariate.History` | `ReadOnlyMemory<float>` | input | caller-supplied series |
| `TimeSeriesForecastRequest.Targets` | `IReadOnlyList<ReadOnlyMemory<float>>` | input | caller-supplied series |
<!-- inventory:end -->
