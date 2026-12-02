using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// llama.cpp's Pocket TTS gen projector (an mmproj, <c>general.architecture</c> <c>clip</c> with <c>clip.gen.audio.projector_type</c> <c>pockettts_gen</c>; HEAD's
/// <c>conversion/pockettts.py</c>) → canonical <c>pockettts</c>, the part of the model the text GGUF (<see cref="PocketTtsGgufMapping"/>) lacks: the flow network
/// <c>a.gen.flow.*</c> (→ <c>flow_lm.flow_net.*</c>), the end-of-speech head <c>a.gen.out_eos</c>, <c>a.gen.input_linear</c>, the latent statistics
/// <c>a.gen.emb_mean</c> / <c>emb_std</c>, the Mimi decoder <c>a.gen.wav.*</c> (→ <c>MimiAdapter</c>'s names under <c>codec.</c>, f16 convolutions as f32) and the
/// predefined voices <c>voice.{name}</c> (→ attachments <c>voice-frames/{name}.f32</c>: the transformer's input rows after <c>bos_before_voice</c>, which the converter
/// fits to the shipped key-value caches). The hyper-parameters come from the tensor shapes as for the safetensors release, the text settings from
/// <c>clip.gen.audio.model_variant</c> (the language folder's name). The voice-cloning encoder (<c>a.*</c> outside <c>a.gen.</c>, files with
/// <c>clip.has_audio_encoder</c>) is not imported. Reached through <see cref="ClipGgufMapping"/>'s <see cref="IGgufArchitectureMapping.ForLayout"/>.
/// </summary>
internal sealed partial class PocketTtsGenGgufMapping : IGgufArchitectureMapping
{
    /// <summary>The projector type of the gen projector.</summary>
    public const string ProjectorType = "pockettts_gen";

    private const string Gen = "a.gen.";
    private const string Wav = "a.gen.wav.";
    private const string VoicePrefix = "voice.";
    private const int HeadDim = 64;
    private const int SampleRate = 24000;
    private const int CodecWindow = 250;
    private const float RopeBase = 10000f;

    /// <summary>The whole mapping, shared.</summary>
    public static readonly PocketTtsGenGgufMapping Instance = new();

    private static readonly Dictionary<string, string> s_names = new(StringComparer.Ordinal)
    {
        ["input_linear.weight"] = "flow_lm.input_linear.weight",
        ["emb_mean"] = "flow_lm.emb_mean",
        ["emb_std"] = "flow_lm.emb_std",
        ["out_eos.weight"] = "flow_lm.out_eos.weight",
        ["out_eos.bias"] = "flow_lm.out_eos.bias",
        ["flow.input_proj.weight"] = "flow_lm.flow_net.input_proj.weight",
        ["flow.input_proj.bias"] = "flow_lm.flow_net.input_proj.bias",
        ["flow.cond_embd.weight"] = "flow_lm.flow_net.cond_embed.weight",
        ["flow.cond_embd.bias"] = "flow_lm.flow_net.cond_embed.bias",
        ["flow.final.proj.weight"] = "flow_lm.flow_net.final_layer.linear.weight",
        ["flow.final.proj.bias"] = "flow_lm.flow_net.final_layer.linear.bias",
        ["flow.final.ada.weight"] = "flow_lm.flow_net.final_layer.adaLN_modulation.1.weight",
        ["flow.final.ada.bias"] = "flow_lm.flow_net.final_layer.adaLN_modulation.1.bias",
        ["wav.quant_out.weight"] = "codec.quantizer.output_proj.weight",
        ["wav.upsample.weight"] = "codec.upsample.weight",
    };

    private static readonly Dictionary<string, string> s_flowBlock = new(StringComparer.Ordinal)
    {
        ["norm"] = "in_ln",
        ["up"] = "mlp.0",
        ["down"] = "mlp.2",
        ["ada"] = "adaLN_modulation.1",
    };

    private static readonly Dictionary<string, string> s_timeEmbed = new(StringComparer.Ordinal)
    {
        ["freqs"] = "freqs",
        ["up.weight"] = "mlp.0.weight",
        ["up.bias"] = "mlp.0.bias",
        ["down.weight"] = "mlp.2.weight",
        ["down.bias"] = "mlp.2.bias",
        ["norm"] = "mlp.3.alpha",
    };

    private static readonly Dictionary<string, string> s_codecLayer = new(StringComparer.Ordinal)
    {
        ["ln1.weight"] = "input_layernorm.weight",
        ["ln1.bias"] = "input_layernorm.bias",
        ["ln2.weight"] = "post_attention_layernorm.weight",
        ["ln2.bias"] = "post_attention_layernorm.bias",
        ["attn_q.weight"] = "self_attn.q_proj.weight",
        ["attn_k.weight"] = "self_attn.k_proj.weight",
        ["attn_v.weight"] = "self_attn.v_proj.weight",
        ["attn_out.weight"] = "self_attn.o_proj.weight",
        ["ffn_up.weight"] = "mlp.fc1.weight",
        ["ffn_down.weight"] = "mlp.fc2.weight",
        ["ls1.weight"] = "self_attn_layer_scale.scale",
        ["ls2.weight"] = "mlp_layer_scale.scale",
    };

    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["clip"];

    /// <inheritdoc/>
    public string Architecture => PocketTtsParameters.Architecture;

    /// <inheritdoc/>
    public bool IsProjector => true;

    /// <summary>Whether a <c>clip</c> file is a Pocket TTS gen projector.</summary>
    /// <param name="g">The metadata view.</param>
    public static bool Matches(GgufMetadataView g) => g.All.GetValueOrDefault("clip.gen.audio.projector_type") as string == ProjectorType;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(GgufMetadataView g)
    {
        foreach (string name in new[] { "a.gen.input_linear.weight", "a.gen.flow.input_proj.weight", "a.gen.wav.seanet.conv_in.weight", "a.gen.wav.seanet.conv_out.weight", "a.gen.wav.upsample.weight" })
        {
            if (g.Tensor(name) is null)
            {
                yield return $"The Pocket TTS gen projector lacks '{name}'.";
            }
        }

        if (Stages(g) == 0)
        {
            yield return "The Pocket TTS gen projector has no SEANet upsampling stages (a.gen.wav.seanet.blk.N.scale_conv).";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        string a = Architecture + ".";
        string c = a + "codec.";
        Shape Dims(string name) => g.Tensor(name)?.Shape ?? throw new NotSupportedException($"The Pocket TTS gen projector lacks '{name}'.");
        long Dim(string name, int axis) => Dims(name)[axis].Fixed;
        int stages = Count(g, i => $"{Wav}seanet.blk.{i}.scale_conv.weight");
        var ratios = Enumerable.Range(0, stages).Select(s => Dim($"{Wav}seanet.blk.{s}.scale_conv.weight", 2) / 2).ToArray();
        long stride = Dim(Wav + "upsample.weight", 2) / 2;
        int codecHidden = (int)Dim(Wav + "seanet.conv_in.weight", 1);
        string res = Wav + "seanet.blk.0.res_conv1.weight";
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "latent_dim"] = (int)Dim(Gen + "input_linear.weight", 1),
            [a + "flow.dim"] = (int)Dim(Gen + "flow.input_proj.weight", 0),
            [a + "flow.depth"] = Count(g, i => $"{Gen}flow.blk.{i}.norm.weight"),
            [a + "flow.time_conditions"] = Count(g, i => $"{Gen}flow.time.{i}.freqs"),
            [a + "sampling.temperature"] = 0.3f,
            [a + "eos_threshold"] = -4f,
            [a + "decode_steps"] = 1,
            [a + "max_chunk_tokens"] = 50,
            [c + "sample_rate"] = SampleRate,
            [c + "frame_rate"] = (float)(SampleRate / (double)(ratios.Aggregate(1L, (x, y) => x * y) * stride)),
            [c + "hidden_size"] = codecHidden,
            [c + "num_filters"] = (int)Dim(Wav + "seanet.conv_out.weight", 1),
            [c + "kernel_size"] = (int)Dim(Wav + "seanet.conv_in.weight", 2),
            [c + "last_kernel_size"] = (int)Dim(Wav + "seanet.conv_out.weight", 2),
            [c + "residual_kernel_size"] = (int)Dim(res, 2),
            [c + "dilation_growth_rate"] = 2,
            [c + "residual_layers"] = 1,
            [c + "compress"] = (int)(Dim(res, 1) / Dim(res, 0)),
            [c + "upsampling_ratios"] = ratios,
            [c + "transformer.layers"] = Count(g, i => $"{Wav}tfm.blk.{i}.ln1.weight"),
            [c + "transformer.heads"] = codecHidden / HeadDim,
            [c + "transformer.head_dim"] = HeadDim,
            [c + "transformer.norm_eps"] = 1e-5f,
            [c + "transformer.sliding_window"] = CodecWindow,
            [c + "transformer.activation"] = "gelu_tanh",
            [c + "transformer.rope_base"] = RopeBase,
            [c + "transformer.rope_style"] = "normal",
        };
        PocketTtsLanguages.AddTo(md, g.All.GetValueOrDefault("clip.gen.audio.model_variant") as string ?? "english");
        return md;
    }

    /// <inheritdoc/>
    public bool IgnoresTensor(string ggufName, GgufMetadataView gguf)
        => ggufName.StartsWith("a.", StringComparison.Ordinal) && !ggufName.StartsWith(Gen, StringComparison.Ordinal);

    /// <inheritdoc/>
    public string? MapAttachmentName(string ggufName, GgufMetadataView gguf)
        => ggufName.StartsWith(VoicePrefix, StringComparison.Ordinal) ? "voice-frames/" + ggufName[VoicePrefix.Length..] + ".f32" : null;

    /// <inheritdoc/>
    public string? MapWeightName(string ggufName, GgufMetadataView g)
    {
        if (!ggufName.StartsWith(Gen, StringComparison.Ordinal))
        {
            return null;
        }

        string rest = ggufName[Gen.Length..];
        if (s_names.TryGetValue(rest, out var name))
        {
            return name;
        }

        if (FlowBlockTensor().Match(rest) is { Success: true } block && s_flowBlock.TryGetValue(block.Groups[2].Value, out var part))
        {
            return $"flow_lm.flow_net.res_blocks.{block.Groups[1].Value}.{part}.{block.Groups[3].Value}";
        }

        if (TimeEmbedTensor().Match(rest) is { Success: true } time && s_timeEmbed.TryGetValue(time.Groups[2].Value, out var timePart))
        {
            return $"flow_lm.flow_net.time_embed.{time.Groups[1].Value}.{timePart}";
        }

        if (CodecLayerTensor().Match(rest) is { Success: true } layer && s_codecLayer.TryGetValue(layer.Groups[2].Value, out var layerPart))
        {
            return $"codec.decoder_transformer.layers.{layer.Groups[1].Value}.{layerPart}";
        }

        return SeanetName(rest, Stages(g));
    }

    /// <inheritdoc/>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView g)
    {
        if (weight.Name == "codec.quantizer.output_proj.weight" && weight.Shape.Rank == 2)
        {
            // The converter squeezes the pointwise convolution's kernel axis.
            weight = weight.As(weight.Name, new Shape(weight.Shape[0], weight.Shape[1], 1));
        }

        // The converter forces the convolution kernels to f16 (ggml has no bf16 convolution); the safetensors import reads the codec in f32.
        if (weight.Type == DataType.F16 || weight.Type == DataType.BF16)
        {
            var source = weight;
            return WeightInfo.Derived(weight.Name, DataType.F32, weight.Shape, () => MemoryMarshal.AsBytes(WeightConversions.ReadFloats(source).AsSpan()).ToArray());
        }

        return weight;
    }

    // The SEANet decoder's tensors by their index in Mimi's decoder.model: conv_in = 0, stage s's transposed convolution = 2 + 3s, its residual block = 3 + 3s
    // (block.1 the dilated convolution, block.3 the pointwise one), conv_out = 3 · stages + 2.
    private static string? SeanetName(string rest, int stages)
    {
        const string p = "codec.decoder.layers.";
        if (SeanetTensor().Match(rest) is not { Success: true } m)
        {
            return null;
        }

        string suffix = m.Groups[4].Value;
        if (m.Groups[1].Value == "conv_in")
        {
            return $"{p}0.{suffix}";
        }

        if (m.Groups[1].Value == "conv_out")
        {
            return $"{p}{(3 * stages) + 2}.{suffix}";
        }

        int stage = int.Parse(m.Groups[2].Value, System.Globalization.CultureInfo.InvariantCulture);
        return m.Groups[3].Value switch
        {
            "scale_conv" => $"{p}{2 + (3 * stage)}.{suffix}",
            "res_conv1" => $"{p}{3 + (3 * stage)}.block.1.{suffix}",
            "res_conv2" => $"{p}{3 + (3 * stage)}.block.3.{suffix}",
            _ => null,
        };
    }

    private static int Stages(GgufMetadataView g) => Count(g, i => $"{Wav}seanet.blk.{i}.scale_conv.weight");

    // Blocks 0, 1, ... whose tensor `name(i)` the file has (the view has no tensor list to search).
    private static int Count(GgufMetadataView g, Func<int, string> name)
    {
        int count = 0;
        while (g.Tensor(name(count)) is not null)
        {
            count++;
        }

        return count;
    }

    [GeneratedRegex(@"^flow\.blk\.(\d+)\.([a-z]+)\.(weight|bias)$", RegexOptions.CultureInvariant)]
    private static partial Regex FlowBlockTensor();

    [GeneratedRegex(@"^flow\.time\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex TimeEmbedTensor();

    [GeneratedRegex(@"^wav\.tfm\.blk\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex CodecLayerTensor();

    [GeneratedRegex(@"^wav\.seanet\.(conv_in|conv_out|blk\.(\d+)\.(scale_conv|res_conv1|res_conv2))\.(weight|bias)$", RegexOptions.CultureInvariant)]
    private static partial Regex SeanetTensor();
}
