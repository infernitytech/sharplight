namespace Sharplight.Scoring;

/// <summary>The image rows of a <see cref="SpanPrompt"/>.</summary>
/// <param name="Positions">Rope positions [rows, axes] (M-RoPE image positions from the model's image prompt layout).</param>
/// <param name="Embeddings">Embedding rows [rows, hidden] (zeros on text rows).</param>
/// <param name="Mask">Per row 1 for an image row, 0 for a text row.</param>
internal sealed record SpanPromptMedia(int[] Positions, float[] Embeddings, float[] Mask);
