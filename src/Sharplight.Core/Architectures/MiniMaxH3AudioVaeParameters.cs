using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>The sizes of MiniMax H3's mono audio VAE (metadata <c>minimax_h3.audio_vae.*</c>).</summary>
/// <param name="SampleRate">The waveform's sample rate (32 kHz).</param>
/// <param name="LatentChannels">The latent width (32).</param>
/// <param name="LatentDim">The encoder trunk's output width and the decoder's input width (2048).</param>
/// <param name="EncoderDim">The width of the encoder's first convolution, doubled by every downsampling block (64).</param>
/// <param name="EncoderRates">The encoder's strides (2, 4, 4, 5, 5).</param>
/// <param name="HeadCount">The heads of the causal-attention projection <c>pre_block</c> (8).</param>
/// <param name="DecoderDim">BigVGAN's first width, halved by every upsampling stage (1024).</param>
/// <param name="DecoderRates">BigVGAN's upsampling rates (5, 5, 2, 2, 2, 2, 2).</param>
/// <param name="DecoderKernels">The kernel sizes of the transposed convolutions (9, 9, 4, 4, 4, 4, 4).</param>
/// <param name="ResblockKernels">The kernel sizes of the AMP blocks of every stage (3, 7, 11).</param>
/// <param name="ResblockDilations">The dilations of the AMP blocks, <see cref="ResblockRounds"/> per block in order (1, 3, 5 each).</param>
internal sealed record MiniMaxH3AudioVaeParameters(int SampleRate, int LatentChannels, int LatentDim, int EncoderDim, int[] EncoderRates, int HeadCount,
    int DecoderDim, int[] DecoderRates, int[] DecoderKernels, int[] ResblockKernels, int[] ResblockDilations)
{
    /// <summary>Samples per latent (800: 40 latents per second at 32 kHz).</summary>
    public int Hop => EncoderRates.Aggregate(1, (a, r) => a * r);

    /// <summary>The rounds (dilations) of every AMP block.</summary>
    public int ResblockRounds => ResblockDilations.Length / ResblockKernels.Length;

    /// <summary>Reads <c>{prefix}{sample_rate, latent_channels, latent_dim, encoder_dim, encoder_rates, head_count, decoder_dim, decoder_rates,
    /// decoder_kernels, resblock_kernels, resblock_dilations}</c>.</summary>
    /// <param name="src">The source.</param>
    /// <param name="prefix">The key prefix, <c>minimax_h3.audio_vae.</c>.</param>
    public static MiniMaxH3AudioVaeParameters Read(ModelSource src, string prefix)
    {
        ArgumentNullException.ThrowIfNull(src);
        var p = new MiniMaxH3AudioVaeParameters(src.Get(prefix + "sample_rate", 32000), src.Get<int>(prefix + "latent_channels"), src.Get<int>(prefix + "latent_dim"),
            src.Get<int>(prefix + "encoder_dim"), src.Get<int[]>(prefix + "encoder_rates"), src.Get(prefix + "head_count", 8), src.Get<int>(prefix + "decoder_dim"),
            src.Get<int[]>(prefix + "decoder_rates"), src.Get<int[]>(prefix + "decoder_kernels"), src.Get<int[]>(prefix + "resblock_kernels"),
            src.Get<int[]>(prefix + "resblock_dilations"));
        int upsampling = p.DecoderRates.Aggregate(1, (a, r) => a * r);
        if (upsampling != p.Hop || p.DecoderKernels.Length != p.DecoderRates.Length || p.ResblockDilations.Length % p.ResblockKernels.Length != 0
            || p.LatentDim % p.HeadCount != 0)
        {
            throw new InvalidDataException($"Inconsistent MiniMax H3 audio VAE: encoder hop {p.Hop}, decoder upsampling {upsampling}, "
                + $"{p.DecoderKernels.Length} kernels for {p.DecoderRates.Length} rates, {p.ResblockDilations.Length} dilations for {p.ResblockKernels.Length} AMP blocks, "
                + $"width {p.LatentDim} over {p.HeadCount} heads.");
        }

        return p;
    }
}
