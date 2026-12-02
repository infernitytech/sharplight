namespace Sharplight.Architectures;

/// <summary>The hyper-parameters of Kyutai TTS's temporal transformer (the <c>decoder.*</c> keys of a <see cref="MoshiAdapter"/> model with cross-attention).</summary>
/// <param name="Layers">Layers.</param>
/// <param name="Hidden">Width.</param>
/// <param name="Heads">Attention heads (self- and cross-attention).</param>
/// <param name="Eps">The RMS norm epsilon.</param>
/// <param name="RopeBase">The rotary base (<c>max_period</c>).</param>
/// <param name="Context">The self-attention window in frames (the package's <c>context</c>: keys less than this many frames back).</param>
/// <param name="MaxFrames">The frames one generation holds at most (the KV cache length).</param>
/// <param name="TextDemux">Whether the text input carries a second text stream (two embedding rows through <c>out1</c> / <c>out2</c>).</param>
/// <param name="CrossAttention">Whether the layers cross-attend to a voice (<c>kyutai/tts-1.6b-en_fr</c>); <c>kyutai/tts-0.75b-en-public</c>'s do not (audio-prefix voices).</param>
internal sealed record MoshiTtsParameters(int Layers, int Hidden, int Heads, float Eps, float RopeBase, int Context, int MaxFrames, bool TextDemux, bool CrossAttention = true)
{
    /// <summary>The width of a head.</summary>
    public int HeadDim => Hidden / Heads;
}
