namespace Sharplight.Llm.Embeddings;

/// <summary>
/// One input sequence of a packed-sequence graph: token ids, (for encoders with token types) their type ids, and how many of its first
/// rows every row attends to (0 = all; fewer for ColBERT's query expansion, whose [MASK] rows are not attended to).
/// </summary>
internal readonly record struct PackedSequence(int[] Tokens, int[]? TokenTypes = null, int AttendRows = 0);
