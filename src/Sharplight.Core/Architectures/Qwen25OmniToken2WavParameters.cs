using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>The hyper-parameters of Qwen2.5-Omni's token2wav (<see cref="Qwen25OmniToken2WavAdapter"/>; metadata keys <c>qwen25_omni_token2wav.*</c>).</summary>
/// <param name="Hidden">The DiT's width (1024).</param>
/// <param name="Layers">The DiT blocks (22).</param>
/// <param name="Heads">The attention heads (16).</param>
/// <param name="HeadDim">The head width (64).</param>
/// <param name="BlockSize">The frames per attention block (24).</param>
/// <param name="LookAheadLayers">The layers that also see the next block.</param>
/// <param name="LookBackwardLayers">The layers that also see the previous block.</param>
/// <param name="Repeats">Mel frames per code (2).</param>
/// <param name="MelBins">Mel bins (80).</param>
/// <param name="RopeTheta">The rotary base of the first head (10000).</param>
/// <param name="SpeakerEmbedding">The ECAPA-TDNN output width (128).</param>
/// <param name="ConditionWidth">The x-vector width (192; the voices' <c>condition.f32</c>).</param>
/// <param name="Speaker">The ECAPA-TDNN speaker encoder.</param>
/// <param name="UpsampleInitialChannel">BigVGAN's first width (1536).</param>
/// <param name="UpsampleRates">BigVGAN's upsampling rates.</param>
/// <param name="UpsampleKernels">BigVGAN's transposed-convolution kernels.</param>
/// <param name="ResblockKernels">The AMP blocks' kernels.</param>
/// <param name="ResblockDilations">The AMP blocks' dilations, three per block.</param>
/// <param name="Steps">The flow's time points (10: nine RK4 steps).</param>
/// <param name="Guidance">The classifier-free guidance scale (0.5).</param>
/// <param name="Sway">The sway coefficient of the time points (−1).</param>
/// <param name="MaxFrames">The most mel frames the DiT generates (its rotary table, <c>max_position_embeddings</c>).</param>
internal sealed record Qwen25OmniToken2WavParameters(
    int Hidden, int Layers, int Heads, int HeadDim, int BlockSize, int[] LookAheadLayers, int[] LookBackwardLayers, int Repeats, int MelBins, double RopeTheta,
    int SpeakerEmbedding, int ConditionWidth, EcapaTdnnParameters Speaker,
    int UpsampleInitialChannel, int[] UpsampleRates, int[] UpsampleKernels, int[] ResblockKernels, int[] ResblockDilations,
    int Steps, double Guidance, double Sway, int MaxFrames)
{
    /// <summary>Reads the parameters from an imported source.</summary>
    /// <param name="src">The source (<c>Qwen25OmniToken2WavImporter</c>).</param>
    public static Qwen25OmniToken2WavParameters From(ModelSource src)
    {
        string a = Qwen25OmniToken2WavAdapter.Architecture + ".";
        int melBins = src.Get(a + "dit.mel_dim", 80);
        int embedding = src.Get(a + "speaker.embedding", 128);
        var speaker = new EcapaTdnnParameters(melBins, embedding, src.Get<int[]>(a + "speaker.channels"), src.Get<int[]>(a + "speaker.kernels"),
            src.Get<int[]>(a + "speaker.dilations"), src.Get(a + "speaker.attention_channels", 64), src.Get(a + "speaker.res2net_scale", 2), src.Get(a + "speaker.se_channels", 64));
        int conditionWidth = (int)src.Weights["dit.input_embed.proj.weight"].Shape[1].Fixed - melBins - embedding
            - (int)src.Weights["dit.text_embed.codec_embed.weight"].Shape[1].Fixed;
        var parameters = new Qwen25OmniToken2WavParameters(
            src.Get(a + "dit.hidden_size", 1024), src.Get(a + "dit.layers", 22), src.Get(a + "dit.heads", 16), src.Get(a + "dit.head_dim", 64), src.Get(a + "dit.block_size", 24),
            src.Get(a + "dit.look_ahead_layers", new[] { 10 }), src.Get(a + "dit.look_backward_layers", new[] { 0, 20 }), src.Get(a + "dit.repeats", 2), melBins,
            src.Get(a + "dit.rope_theta", 10000.0), embedding, conditionWidth, speaker,
            src.Get(a + "bigvgan.upsample_initial_channel", 1536), src.Get<int[]>(a + "bigvgan.upsample_rates"), src.Get<int[]>(a + "bigvgan.upsample_kernel_sizes"),
            src.Get<int[]>(a + "bigvgan.resblock_kernel_sizes"), src.Get<int[]>(a + "bigvgan.resblock_dilations"),
            src.Get(a + "flow.steps", 10), src.Get(a + "flow.guidance", 0.5), src.Get(a + "flow.sway", -1.0), src.Get(a + "dit.max_frames", 32768));
        if (parameters.ResblockDilations.Length != 3 * parameters.ResblockKernels.Length || parameters.UpsampleRates.Length != parameters.UpsampleKernels.Length
            || parameters.HeadDim % 2 != 0 || parameters.Steps < 2 || src.Get(a + "bigvgan.mel_dim", melBins) != melBins)
        {
            throw new InvalidDataException("qwen25_omni_token2wav: inconsistent hyper-parameters (resblock dilations, upsampling stages, head width, flow steps or mel bins).");
        }

        return parameters;
    }
}
