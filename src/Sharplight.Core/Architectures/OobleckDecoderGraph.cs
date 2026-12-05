using Sharplight.Graph;

namespace Sharplight.Architectures;

/// <summary>
/// The decoder of the Oobleck audio autoencoder (Stable Audio's VAE, diffusers <c>AutoencoderOobleck</c>; ACE-Step and Stable Audio Open use it) over time-major signals:
/// an input convolution, upsampling blocks (snake, transposed convolution, three dilated residual units) and an output snake and convolution. Weights under a prefix
/// (<c>{prefix}conv1</c>, <c>{prefix}block.{i}.{snake1, conv_t1, res_unit{1,2,3}.{snake1, conv1, snake2, conv2}}</c>, <c>{prefix}snake1</c>, <c>{prefix}conv2</c>) with the weight
/// normalization folded and the snake parameters flattened to <c>[C]</c> (log-scale <c>alpha</c> and <c>beta</c>).
/// </summary>
internal static class OobleckDecoderGraph
{
    /// <summary>Emits the decoder: latents <c>[T, C]</c> to audio <c>[T · product of the strides, channels]</c>.</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="x">The latents.</param>
    /// <param name="prefix">The weight prefix of the decoder (<c>vae.decoder.</c>).</param>
    /// <param name="upsampling">The upsampling strides, deep to shallow.</param>
    public static Value Build(GraphBuilder b, Value x, string prefix, IReadOnlyList<long> upsampling)
    {
        x = b.Conv1dModule(x, prefix + "conv1", 3);
        for (int i = 0; i < upsampling.Count; i++)
        {
            using var _ = b.Group($"{prefix}block.{i}");
            string n = $"{prefix}block.{i}.";
            long stride = upsampling[i];
            x = SnakeActivation.ApplyBeta(b, x, n + "snake1");
            long crop = (stride + 1) / 2;
            x = b.Emit1("ConvTranspose1d", [x, b.Weight(n + "conv_t1.weight"), b.Weight(n + "conv_t1.bias")],
                Attributes.From(("stride", stride), ("crop_left", crop), ("crop_right", crop)));
            x = VocoderBlocks.SnakeResidualUnit(b, x, n + "res_unit1.", 1, SnakeActivation.ApplyBeta);
            x = VocoderBlocks.SnakeResidualUnit(b, x, n + "res_unit2.", 3, SnakeActivation.ApplyBeta);
            x = VocoderBlocks.SnakeResidualUnit(b, x, n + "res_unit3.", 9, SnakeActivation.ApplyBeta);
        }

        x = SnakeActivation.ApplyBeta(b, x, prefix + "snake1");
        return b.Conv1dModule(x, prefix + "conv2", 3);
    }
}
