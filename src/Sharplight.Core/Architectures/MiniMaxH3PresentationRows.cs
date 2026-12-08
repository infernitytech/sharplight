namespace Sharplight.Architectures;

/// <summary>
/// The inputs of MiniMax H3's <see cref="VideoGeneration.VideoDiffusionGraphs.TextEncode"/> graph for one presentation
/// (<see cref="MiniMaxH3Presentation"/>), built for <see cref="Rows"/> rows (dimension
/// <see cref="VideoGeneration.VideoDiffusionGraphs.ContextLengthDimension"/>), and the modality tag of every row for the denoiser's layout
/// (<see cref="MiniMaxH3Layout.Build"/>).
/// </summary>
internal sealed class MiniMaxH3PresentationRows
{
    /// <summary>Token id per row (0 on the rows of a picture, whose embeddings replace the token's).</summary>
    public required int[] Tokens { get; init; }

    /// <summary>Per row: <see cref="MiniMaxH3Layout.TextTag"/>, or <see cref="MiniMaxH3Layout.VideoTag"/> for a vision block (its begin / end tokens included).</summary>
    public required int[] Tags { get; init; }

    /// <summary>
    /// The graph's <c>positions</c> input: M-RoPE positions [rows, <see cref="PositionAxes"/>] (transformers' <c>get_rope_index</c>); null when
    /// the text encoder has no vision tower (its graph numbers the rows itself).
    /// </summary>
    public int[]? Positions { get; init; }

    /// <summary>Columns of <see cref="Positions"/>.</summary>
    public int PositionAxes { get; init; }

    /// <summary>
    /// The graph's <c>embeddings</c> input [rows, <see cref="EmbeddingWidth"/>]: the tower's rows (with their DeepStack blocks) on the
    /// pictures' rows, zero elsewhere; null without a vision tower.
    /// </summary>
    public float[]? Embeddings { get; init; }

    /// <summary>Columns of <see cref="Embeddings"/>.</summary>
    public int EmbeddingWidth { get; init; }

    /// <summary>The graph's <c>embedding_mask</c> input [rows, 1]: 1 on the pictures' rows; null without a vision tower.</summary>
    public float[]? Mask { get; init; }

    /// <summary>Number of rows.</summary>
    public int Rows => Tokens.Length;
}
