namespace Sharplight.Llm.Embeddings;

/// <summary>The media rows of a <see cref="PackedSequence"/>.</summary>
/// <param name="Embeddings">The vision encoder's rows (row-major).</param>
/// <param name="Rows">Per sequence row: the embedding row that replaces its token embedding, or -1 for a text row.</param>
internal sealed record PackedMedia(float[] Embeddings, int[] Rows);
