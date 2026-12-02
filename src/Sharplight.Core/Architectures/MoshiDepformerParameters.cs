namespace Sharplight.Architectures;

/// <summary>The hyper-parameters of Moshi's depformer (<c>moshi.depformer.*</c>).</summary>
/// <param name="Steps">The codebooks it predicts per frame.</param>
/// <param name="Hidden">Its width.</param>
/// <param name="Layers">Its layers.</param>
/// <param name="Heads">Attention heads.</param>
/// <param name="Eps">The RMS norm epsilon.</param>
/// <param name="TemporalHidden">The width of the temporal transformer's output (the input of every step).</param>
/// <param name="Card">The codebook size (the logits of a step).</param>
internal sealed record MoshiDepformerParameters(int Steps, int Hidden, int Layers, int Heads, float Eps, int TemporalHidden, int Card)
{
    /// <summary>The width of a head.</summary>
    public int HeadDim => Hidden / Heads;

    /// <summary>
    /// The weight set of each step (input projection and layer weights; <c>depformer_weights_per_step_schedule</c>, Kyutai TTS shares sets between steps), or
    /// <see langword="null"/> for one set per step.
    /// </summary>
    public int[]? Schedule { get; init; }

    /// <summary>Whether the codebook embeddings are low-rank (a narrow table and an up-projection, <c>depth.{k}.embedding.up.weight</c>).</summary>
    public bool LowRank { get; init; }

    /// <summary>Whether the text token of step 0 carries a second text stream (<c>(second + 1) · (text card + 1) + first</c>, both through the same table and their own projection).</summary>
    public bool TextDemux { get; init; }

    /// <summary>The weight set of step <paramref name="step"/>.</summary>
    public int WeightSet(int step) => Schedule?[step] ?? step;
}
