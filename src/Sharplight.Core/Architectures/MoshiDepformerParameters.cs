namespace Sharplight.Architectures;

/// <summary>The hyper-parameters of Moshi's depformer (<c>moshi.depformer.*</c>).</summary>
/// <param name="Steps">The codebooks it predicts per frame, one weight set per step.</param>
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
}
