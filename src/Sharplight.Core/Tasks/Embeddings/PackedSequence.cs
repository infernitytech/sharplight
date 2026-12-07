namespace Sharplight.Embeddings;

/// <summary>
/// One input sequence of a packed-sequence graph: token ids, (for encoders with token types) their type ids, and how many of its first
/// rows every row attends to (0 = all; fewer for ColBERT's query expansion, whose [MASK] rows are not attended to). Graphs with media inputs
/// also take the rows' rope positions (tokens × axes; null = consecutive) and an image's embedding rows. <paramref name="AfterPrefix"/>: the
/// sequence continues the shared prefix of its <see cref="PackedBatchRunner"/> call (#2074): its consecutive positions start after the
/// prefix and its rows also attend to the prefix rows, which the runner places once per pass.
/// </summary>
internal readonly record struct PackedSequence(int[] Tokens, int[]? TokenTypes = null, int AttendRows = 0, int[]? Positions = null, PackedMedia? Media = null,
    bool AfterPrefix = false);
