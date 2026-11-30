namespace Sharplight.Llm.Embeddings;

/// <summary>
/// One input sequence of a packed-sequence graph: token ids, (for encoders with token types) their type ids, and how many of its first
/// rows every row attends to (0 = all; fewer for ColBERT's query expansion, whose [MASK] rows are not attended to). Graphs with media inputs
/// also take the rows' rope positions (tokens × axes; null = consecutive) and an image's embedding rows.
/// </summary>
internal readonly record struct PackedSequence(int[] Tokens, int[]? TokenTypes = null, int AttendRows = 0, int[]? Positions = null, PackedMedia? Media = null);
