namespace Sharplight.Architectures;

/// <summary>The shape of an OpenVLA-OFT model.</summary>
/// <param name="Layers">Language-model layers.</param>
/// <param name="Hidden">Language-model width.</param>
/// <param name="Heads">Attention heads.</param>
/// <param name="KvHeads">Key / value heads.</param>
/// <param name="HeadDim">Head size.</param>
/// <param name="NormEps">RMS norm epsilon.</param>
/// <param name="RopeBase">RoPE base.</param>
/// <param name="Horizon">Action chunk length.</param>
/// <param name="ActionDim">Values per action.</param>
/// <param name="HeadBlocks">Residual blocks of the action head.</param>
/// <param name="ProprioWidth">The proprio projector's input width (0: none).</param>
internal sealed record OpenVlaOftParameters(int Layers, int Hidden, int Heads, int KvHeads, int HeadDim, float NormEps, float RopeBase, int Horizon, int ActionDim,
    int HeadBlocks, int ProprioWidth)
{
    /// <summary>The rows the action head reads.</summary>
    public int ActionRows => Horizon * ActionDim;
}
