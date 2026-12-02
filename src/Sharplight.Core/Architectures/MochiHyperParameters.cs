using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>Hyper-parameters of a Mochi transformer (<c>MochiTransformer3DModel</c>), read from <c>mochi.transformer.*</c>.</summary>
internal sealed record MochiHyperParameters
{
    /// <summary>Latent channels of the input.</summary>
    public required int LatentChannels { get; init; }

    /// <summary>Latent channels of the prediction.</summary>
    public required int OutChannels { get; init; }

    /// <summary>Attention heads.</summary>
    public required int HeadCount { get; init; }

    /// <summary>Width per head.</summary>
    public required int HeadDim { get; init; }

    /// <summary>Transformer blocks (the last one updates only the video stream).</summary>
    public required int LayerCount { get; init; }

    /// <summary>Latent pixels per token along each spatial axis.</summary>
    public required int PatchSize { get; init; }

    /// <summary>Width of the text stream (<c>pooled_projection_dim</c>: the asymmetric DiT's narrower caption width).</summary>
    public required int TextWidth { get; init; }

    /// <summary>Width of the text conditioning (the T5 hidden size).</summary>
    public required int TextDim { get; init; }

    /// <summary>Heads of the attention pooling of the text conditioning.</summary>
    public required int PoolHeads { get; init; }

    /// <summary>Video stream width.</summary>
    public int HiddenSize => HeadCount * HeadDim;

    /// <summary>Reads the keys.</summary>
    /// <param name="source">The canonical source.</param>
    /// <param name="prefix">The architecture prefix (<c>mochi.</c>).</param>
    public static MochiHyperParameters Read(ModelSource source, string prefix)
    {
        string p = prefix + "transformer.";
        int latent = source.Get(p + "latent_channels", 12);
        return new MochiHyperParameters
        {
            LatentChannels = latent,
            OutChannels = source.Get(p + "out_channels", latent),
            HeadCount = source.Get<int>(p + "head_count"),
            HeadDim = source.Get<int>(p + "head_dim"),
            LayerCount = source.Get<int>(p + "layer_count"),
            PatchSize = source.Get(p + "patch_size", 2),
            TextWidth = source.Get(p + "text_width", 1536),
            TextDim = source.Get(p + "text_dim", 4096),
            PoolHeads = source.Get(p + "pool_heads", 8),
        };
    }
}
