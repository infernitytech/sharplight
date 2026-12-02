using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>The hyper-parameters of a Pocket TTS model (canonical architecture <see cref="Architecture"/>, see <see cref="PocketTtsAdapter"/>).</summary>
/// <param name="Layers">Layers of the flow language model's transformer.</param>
/// <param name="Hidden">Width of the transformer.</param>
/// <param name="Heads">Attention heads.</param>
/// <param name="HeadDim">Width of a head.</param>
/// <param name="Intermediate">Width of the feed-forward layers.</param>
/// <param name="RopeBase">The rotary base (adjacent-pair rotation).</param>
/// <param name="LatentDim">Width of a latent frame.</param>
/// <param name="FlowDim">Width of the flow network.</param>
/// <param name="FlowDepth">Residual blocks of the flow network.</param>
/// <param name="TimeConditions">Time conditions of the flow network (2 for Lagrangian self-distillation: start and target time).</param>
/// <param name="TextRows">Rows of the text embedding table (the tokenizer's vocabulary plus the padding row).</param>
/// <param name="ContextLength">Rows of the key-value caches (voice, text and frames of one chunk).</param>
internal sealed record PocketTtsParameters(int Layers, int Hidden, int Heads, int HeadDim, int Intermediate, float RopeBase, int LatentDim, int FlowDim, int FlowDepth,
    int TimeConditions, int TextRows, int ContextLength)
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "pockettts";

    /// <summary>The layer norm epsilon of the transformer.</summary>
    public const float Eps = 1e-5f;

    /// <summary>The layer norm epsilon of the flow network.</summary>
    public const float FlowEps = 1e-6f;

    /// <summary>Reads the parameters of a canonical source.</summary>
    /// <param name="source">A source of architecture <see cref="Architecture"/>.</param>
    public static PocketTtsParameters From(ModelSource source)
    {
        string a = Architecture + ".";
        int hidden = source.Get<int>(a + "hidden_size");
        int heads = source.Get<int>(a + "attention.head_count");
        return new PocketTtsParameters(source.Get<int>(a + "layer_count"), hidden, heads, hidden / heads, source.Get<int>(a + "intermediate_size"),
            source.Get<float>(a + "rope.base"), source.Get<int>(a + "latent_dim"), source.Get<int>(a + "flow.dim"), source.Get<int>(a + "flow.depth"),
            source.Get<int>(a + "flow.time_conditions"), source.Get<int>(a + "text_rows"), source.Get(a + "context_length", 1024));
    }
}
