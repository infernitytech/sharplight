using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// llama.cpp's Qwen3-TTS gen projector (an mmproj, <c>general.architecture</c> <c>clip</c> with <c>clip.gen.audio.projector_type</c> <c>qwen3tts_gen</c>;
/// <c>conversion/qwen3tts.py</c>, <c>Qwen3TTSSpeakerEncoderModel</c>) → canonical <c>qwen3_tts</c>, the parts the text GGUF (<see cref="Qwen3TtsGgufMapping"/>) lacks,
/// under the names of the safetensors import (<c>Qwen3TtsHfMapping</c>, <c>Qwen3TtsTokenizerHfMapping</c>):
/// <list type="bullet">
/// <item>the code predictor <c>a.gen.code.*</c> → <c>code_predictor.</c> + the canonical decoder names, hyper-parameters under <c>qwen3_tts.code_predictor.decoder.*</c>;
/// its stacked codebook embeddings and heads → <c>qwen3_tts.code_predictor.{embedding,head}.{i}.weight</c>, <c>proj_in</c> → <c>qwen3_tts.code_predictor.projection.*</c>;</item>
/// <item>the 12 Hz codec under <c>codec.</c> with its hyper-parameters as <c>qwen3_tts_codec.*</c> (<c>Qwen3TtsAdapter.Combine</c> turns them into the vocoder source): the
/// decoder <c>a.gen.wav.*</c> → <c>decoder.*</c>, its snake parameters as the converter folds them (e^alpha, 1 / (e^beta + 1e-9)) under <c>.alpha_exp</c> /
/// <c>.beta_inverse</c>; the Mimi encoder <c>a.seanet.*</c>, <c>a.downsample.*</c>, <c>a.gen.enc.*</c> → <c>MimiAdapter</c>'s names (the codebooks the tokenizer emits,
/// no output projections). The converter writes the codec's convolutions and the encoder transformer's matrices in f16; they are read as f32.</item>
/// <item>a voice-cloning (Base) model's ECAPA-TDNN speaker encoder (<c>clip.audio.projector_type</c> <c>qwen3tts_spkenc</c>: <c>a.conv1d</c>, <c>a.blk.*</c>, <c>a.conv_out</c>,
/// <c>a.asp_*</c>, <c>mm.a.fc</c>) → <c>speaker_encoder.*</c> with its hyper-parameters and the log-mel filter attachment; such a file also sets
/// <c>qwen3_tts.interleaved_text</c>.</item>
/// </list>
/// The codec's settings that are not tensor shapes are the release's (one tokenizer for every Qwen3-TTS model; llama.cpp hard-codes them too). The talker's codec
/// embedding (<c>a.gen.code.out_embd</c>) is the text GGUF's codec rows and is not imported twice. Reached through <see cref="ClipGgufMapping"/>'s
/// <see cref="IGgufArchitectureMapping.ForLayout"/>.
/// </summary>
internal sealed partial class Qwen3TtsGenGgufMapping : IGgufArchitectureMapping, IGgufSplitMapping
{
    /// <summary>The projector type of the gen projector.</summary>
    public const string ProjectorType = "qwen3tts_gen";

    /// <summary>The prefix of the codec's weights.</summary>
    public const string CodecPrefix = "codec.";

    private const string Architecture_ = Qwen3TtsGgufMapping.CanonicalArchitecture;
    private const string Codec = "qwen3_tts_codec.";
    private const string Code = "a.gen.code.";
    private const string Wav = "a.gen.wav.";
    private const string Enc = "a.gen.enc.";
    private const string CodePredictor = "code_predictor.";
    private const string SpeakerEncoder = "speaker_encoder.";
    private const string SpeakerFeaturesFilters = "speaker-features/mel-filters";

    // The codec's settings (speech_tokenizer/config.json of every Qwen3-TTS release).
    private const int SampleRate = 24000;
    private const float FrameRate = 12.5f;
    private const float NormEps = 1e-5f;
    private const int EncoderHeadDim = 64;
    private const int EncoderWindow = 250;
    private const float RopeBase = 10000f;
    private const int DecoderHeadDim = 64;
    private const int DecoderWindow = 72;

    // The talker's code predictor (talker_config.code_predictor_config of every release).
    private const float CodePredictorRopeBase = 1000000f;
    private const int CodePredictorContext = 65536;

    // The speaker encoder's fixed parts (Qwen3TtsHfMapping's defaults; the converter writes the mel bins only).
    private static readonly int[] s_speakerDilations = [1, 2, 3, 4, 1];
    private const int SpeakerFftSize = 1024;
    private const int SpeakerHopLength = 256;
    private const double SpeakerMaxFrequency = 12000;

    /// <summary>The whole mapping, shared.</summary>
    public static readonly Qwen3TtsGenGgufMapping Instance = new();

    private static readonly Dictionary<string, string> s_codeLayer = new(StringComparer.Ordinal)
    {
        ["ln1"] = "attn_norm",
        ["ln2"] = "ffn_norm",
        ["attn_out"] = "attn_output",
        ["attn_q"] = "attn_q",
        ["attn_k"] = "attn_k",
        ["attn_v"] = "attn_v",
        ["attn_q_norm"] = "attn_q_norm",
        ["attn_k_norm"] = "attn_k_norm",
        ["ffn_gate"] = "ffn_gate",
        ["ffn_up"] = "ffn_up",
        ["ffn_down"] = "ffn_down",
    };

    private static readonly Dictionary<string, string> s_wavLayer = new(StringComparer.Ordinal)
    {
        ["ln1.weight"] = "input_layernorm.weight",
        ["ln2.weight"] = "post_attention_layernorm.weight",
        ["attn_q.weight"] = "self_attn.q_proj.weight",
        ["attn_k.weight"] = "self_attn.k_proj.weight",
        ["attn_v.weight"] = "self_attn.v_proj.weight",
        ["attn_out.weight"] = "self_attn.o_proj.weight",
        ["ls1.weight"] = "self_attn_layer_scale.scale",
        ["ffn_gate.weight"] = "mlp.gate_proj.weight",
        ["ffn_up.weight"] = "mlp.up_proj.weight",
        ["ffn_down.weight"] = "mlp.down_proj.weight",
        ["ls2.weight"] = "mlp_layer_scale.scale",
    };

    private static readonly Dictionary<string, string> s_encoderLayer = new(StringComparer.Ordinal)
    {
        ["ln1.weight"] = "input_layernorm.weight",
        ["ln1.bias"] = "input_layernorm.bias",
        ["ln2.weight"] = "post_attention_layernorm.weight",
        ["ln2.bias"] = "post_attention_layernorm.bias",
        ["attn_q.weight"] = "self_attn.q_proj.weight",
        ["attn_k.weight"] = "self_attn.k_proj.weight",
        ["attn_v.weight"] = "self_attn.v_proj.weight",
        ["attn_out.weight"] = "self_attn.o_proj.weight",
        ["ls1.weight"] = "self_attn_layer_scale.scale",
        ["ffn_up.weight"] = "mlp.fc1.weight",
        ["ffn_down.weight"] = "mlp.fc2.weight",
        ["ls2.weight"] = "mlp_layer_scale.scale",
    };

    private static readonly Dictionary<string, string> s_upsample = new(StringComparer.Ordinal)
    {
        ["conv"] = "0",
        ["dwconv"] = "1.dwconv",
        ["norm"] = "1.norm",
        ["pw1"] = "1.pwconv1",
        ["pw2"] = "1.pwconv2",
    };

    private static readonly Dictionary<string, string> s_names = new(StringComparer.Ordinal)
    {
        [Code + "output_norm.weight"] = CodePredictor + "output_norm.weight",
        [Code + "proj_in.weight"] = Architecture_ + ".code_predictor.projection.weight",
        [Code + "proj_in.bias"] = Architecture_ + ".code_predictor.projection.bias",
        [Wav + "quant.first.in_proj.weight"] = CodecPrefix + "decoder.quantizer.first.input_proj.weight",
        [Wav + "quant.first.out_proj.weight"] = CodecPrefix + "decoder.quantizer.first.output_proj.weight",
        [Wav + "quant.first.codebook.weight"] = CodecPrefix + "decoder.quantizer.first.layers.0.embed",
        [Wav + "quant.rest.in_proj.weight"] = CodecPrefix + "decoder.quantizer.rest.input_proj.weight",
        [Wav + "quant.rest.out_proj.weight"] = CodecPrefix + "decoder.quantizer.rest.output_proj.weight",
        [Wav + "pre_conv.weight"] = CodecPrefix + "decoder.pre_conv.weight",
        [Wav + "pre_conv.bias"] = CodecPrefix + "decoder.pre_conv.bias",
        [Wav + "tfm.in_proj.weight"] = CodecPrefix + "decoder.pre_transformer.input_proj.weight",
        [Wav + "tfm.in_proj.bias"] = CodecPrefix + "decoder.pre_transformer.input_proj.bias",
        [Wav + "tfm.out_proj.weight"] = CodecPrefix + "decoder.pre_transformer.output_proj.weight",
        [Wav + "tfm.out_proj.bias"] = CodecPrefix + "decoder.pre_transformer.output_proj.bias",
        [Wav + "tfm.output_norm.weight"] = CodecPrefix + "decoder.pre_transformer.norm.weight",
        [Wav + "dac.entry.weight"] = CodecPrefix + "decoder.decoder.0.weight",
        [Wav + "dac.entry.bias"] = CodecPrefix + "decoder.decoder.0.bias",
        ["a.downsample.conv.weight"] = CodecPrefix + "downsample.weight",
        [Enc + "quant.first.in_proj.weight"] = CodecPrefix + "quantizer.semantic.input_proj.weight",
        [Enc + "quant.first.codebook.weight"] = CodecPrefix + "quantizer.semantic.layers.0.embed",
        [Enc + "quant.rest.in_proj.weight"] = CodecPrefix + "quantizer.acoustic.input_proj.weight",
        ["a.conv1d.0.weight"] = SpeakerEncoder + "blocks.0.conv.weight",
        ["a.conv1d.0.bias"] = SpeakerEncoder + "blocks.0.conv.bias",
        ["a.conv_out.weight"] = SpeakerEncoder + "mfa.conv.weight",
        ["a.conv_out.bias"] = SpeakerEncoder + "mfa.conv.bias",
        ["a.asp_tdnn.weight"] = SpeakerEncoder + "asp.tdnn.conv.weight",
        ["a.asp_tdnn.bias"] = SpeakerEncoder + "asp.tdnn.conv.bias",
        ["a.asp_attn.weight"] = SpeakerEncoder + "asp.conv.weight",
        ["a.asp_attn.bias"] = SpeakerEncoder + "asp.conv.bias",
        ["mm.a.fc.weight"] = SpeakerEncoder + "fc.weight",
        ["mm.a.fc.bias"] = SpeakerEncoder + "fc.bias",
    };

    private static readonly Dictionary<string, string> s_speakerBlock = new(StringComparer.Ordinal)
    {
        ["se_conv1"] = "se_block.conv1",
        ["se_conv2"] = "se_block.conv2",
        ["conv_pw1"] = "tdnn1.conv",
        ["conv_pw2"] = "tdnn2.conv",
    };

    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["clip"];

    /// <inheritdoc/>
    public string Architecture => Architecture_;

    /// <inheritdoc/>
    public bool IsProjector => true;

    /// <summary>Whether a <c>clip</c> file is a Qwen3-TTS gen projector.</summary>
    /// <param name="g">The metadata view.</param>
    public static bool Matches(GgufMetadataView g) => g.All.GetValueOrDefault("clip.gen.audio.projector_type") as string == ProjectorType;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(GgufMetadataView g)
    {
        foreach (string name in new[] { Code + "head.weight", Code + "embd.weight", Code + "output_norm.weight", Wav + "quant.first.codebook.weight", Wav + "quant.rest.codebook.weight",
            Wav + "dac.entry.weight", Wav + "dac.post_conv.weight" })
        {
            if (g.Tensor(name) is null)
            {
                yield return $"The Qwen3-TTS gen projector lacks '{name}'.";
            }
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        long Dim(string name, int axis) => (g.Tensor(name) ?? throw new NotSupportedException($"The Qwen3-TTS gen projector lacks '{name}'.")).Shape[axis].Fixed;
        string a = Architecture + ".";
        string p = a + "code_predictor." + GgufDecoderHyperParameters.Prefix;
        int heads = Int(g, "clip.gen.audio.attention.head_count");
        int headDim = (int)Dim(Code + "blk.0.attn_q.weight", 0) / heads;
        var head = g.Tensor(Code + "head.weight")!.Shape;
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [p + "layer_count"] = Int(g, "clip.gen.audio.block_count"),
            [p + "hidden_size"] = Int(g, "clip.gen.audio.embedding_length"),
            [p + "ffn_hidden_size"] = Int(g, "clip.gen.audio.feed_forward_length"),
            [p + "norm_eps"] = Convert.ToSingle(g.All["clip.gen.audio.attention.layer_norm_epsilon"], CultureInfo.InvariantCulture),
            [p + "attention.head_count"] = heads,
            [p + "attention.kv_head_count"] = Int(g, "clip.gen.audio.attention.head_count_kv"),
            [p + "attention.head_dim"] = headDim,
            [p + "rope.dim"] = headDim,
            [p + "rope.base"] = CodePredictorRopeBase,
            [p + "rope.style"] = "neox",
            [p + "mlp.activation"] = "silu",
            [p + "context_length"] = CodePredictorContext,
            [a + "code_groups"] = (int)head[0].Fixed + 1,
        };

        // The codec: the decoder's widths and stages from its tensors.
        int stages = Count(g, i => $"{Wav}dac.blk.{i}.conv.weight");
        int upsampling = Count(g, i => $"{Wav}up.blk.{i}.conv.weight");
        md[Codec + "decoder.hidden_size"] = (int)Dim(Wav + "tfm.in_proj.weight", 0);
        md[Codec + "decoder.latent_dim"] = (int)Dim(Wav + "tfm.in_proj.weight", 1);
        md[Codec + "decoder.codebook_dim"] = (int)Dim(Wav + "quant.first.out_proj.weight", 0);
        md[Codec + "decoder.codebook_size"] = (int)Dim(Wav + "quant.first.codebook.weight", 0);
        md[Codec + "decoder.dim"] = (int)Dim(Wav + "dac.entry.weight", 0);
        md[Codec + "decoder.layers"] = Count(g, i => $"{Wav}tfm.blk.{i}.ln1.weight");
        md[Codec + "decoder.heads"] = (int)Dim(Wav + "tfm.blk.0.attn_q.weight", 0) / DecoderHeadDim;
        md[Codec + "decoder.head_dim"] = DecoderHeadDim;
        md[Codec + "decoder.norm_eps"] = NormEps;
        md[Codec + "decoder.sliding_window"] = DecoderWindow;
        md[Codec + "decoder.rope_base"] = RopeBase;
        md[Codec + "decoder.quantizers"] = (int)Dim(Wav + "quant.rest.codebook.weight", 0) + 1;
        md[Codec + "decoder.semantic_quantizers"] = 1;
        md[Codec + "decoder.upsample_rates"] = Enumerable.Range(0, stages).Select(i => Dim($"{Wav}dac.blk.{i}.conv.weight", 2) / 2).ToArray();
        md[Codec + "decoder.upsampling_ratios"] = Enumerable.Range(0, upsampling).Select(i => Dim($"{Wav}up.blk.{i}.conv.weight", 2)).ToArray();
        if (g.Tensor("a.seanet.conv_in.weight") is not null)
        {
            AddEncoder(md, g, Dim);
        }

        if (HasSpeakerEncoder(g))
        {
            AddSpeakerEncoder(md, g, Dim);
            md[a + "interleaved_text"] = true;
            md[a + "instructions"] = false;
        }

        return md;
    }

    /// <inheritdoc/>
    public bool IgnoresTensor(string ggufName, GgufMetadataView gguf) => ggufName == Code + "out_embd.weight";

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, IWeightSource> SyntheticAttachments(GgufMetadataView g)
    {
        if (!HasSpeakerEncoder(g))
        {
            return new Dictionary<string, IWeightSource>();
        }

        int bins = Int(g, "clip.audio.num_mel_bins");
        return new Dictionary<string, IWeightSource>(StringComparer.Ordinal)
        {
            [SpeakerFeaturesFilters] = new MemoryWeightSource(
                () => MemoryMarshal.AsBytes(SlaneyMelFilterBank.Create(bins, SpeakerFftSize, SampleRate, 0.0, SpeakerMaxFrequency).AsSpan()).ToArray()),
        };
    }

    /// <inheritdoc/>
    public IReadOnlyList<WeightInfo>? Split(string ggufName, WeightInfo tensor, GgufMetadataView g)
    {
        string a = Architecture + ".";
        switch (ggufName)
        {
            case Code + "head.weight":
            case Code + "embd.weight":
            {
                bool isHead = ggufName == Code + "head.weight";
                var parts = Stack(tensor, i => $"{a}code_predictor.{(isHead ? "head" : "embedding")}.{i}.weight");
                if (isHead)
                {
                    parts.Add(parts[0].As(CodePredictor + "lm_head.weight"));
                }

                // The code predictor's decoder takes embedding rows only; its first head stands in for the vocabulary, and for the embedding table where the
                // embeddings have the talker's width (1.7B), as in the safetensors import.
                var embedding = g.Tensor(Code + "embd.weight")!.Shape;
                bool sameWidth = embedding[-1].Fixed == g.Tensor(Code + "head.weight")!.Shape[-1].Fixed;
                if (isHead != sameWidth)
                {
                    parts.Add(parts[0].As(CodePredictor + "token_embedding.weight"));
                }

                return parts;
            }

            case Wav + "quant.rest.codebook.weight":
                return Stack(tensor, i => $"{CodecPrefix}decoder.quantizer.rest.layers.{i}.embed");
            case Enc + "quant.rest.codebook.weight":
                return Stack(tensor, i => $"{CodecPrefix}quantizer.acoustic.layers.{i}.embed");
            default:
                return null;
        }
    }

    /// <inheritdoc/>
    public string? MapWeightName(string ggufName, GgufMetadataView g)
    {
        if (s_names.TryGetValue(ggufName, out var name))
        {
            return name;
        }

        if (CodeLayer().Match(ggufName) is { Success: true } code && s_codeLayer.TryGetValue(code.Groups[2].Value, out var gguf))
        {
            return Decoder.MapWeightName($"blk.{code.Groups[1].Value}.{gguf}.{code.Groups[3].Value}", g) is { } canonical ? CodePredictor + canonical : null;
        }

        if (WavLayer().Match(ggufName) is { Success: true } wav && s_wavLayer.TryGetValue(wav.Groups[2].Value, out var wavName))
        {
            return $"{CodecPrefix}decoder.pre_transformer.layers.{wav.Groups[1].Value}.{wavName}";
        }

        if (Upsample().Match(ggufName) is { Success: true } up)
        {
            string part = up.Groups[2].Value;
            return part == "gamma"
                ? $"{CodecPrefix}decoder.upsample.{up.Groups[1].Value}.1.gamma"
                : s_upsample.TryGetValue(part, out var upName) ? $"{CodecPrefix}decoder.upsample.{up.Groups[1].Value}.{upName}.{up.Groups[3].Value}" : null;
        }

        if (Vocoder().Match(ggufName) is { Success: true } dac)
        {
            return VocoderName(dac, Count(g, i => $"{Wav}dac.blk.{i}.conv.weight"));
        }

        if (Seanet().Match(ggufName) is { Success: true } seanet)
        {
            return SeanetName(seanet, Count(g, i => $"a.seanet.blk.{i}.scale_conv.weight"));
        }

        if (EncoderLayer().Match(ggufName) is { Success: true } enc && s_encoderLayer.TryGetValue(enc.Groups[2].Value, out var encName))
        {
            return $"{CodecPrefix}encoder_transformer.layers.{enc.Groups[1].Value}.{encName}";
        }

        if (SpeakerBlock().Match(ggufName) is { Success: true } spk)
        {
            string block = $"{SpeakerEncoder}blocks.{spk.Groups[1].Value}.";
            string suffix = spk.Groups[4].Value;
            return spk.Groups[2].Value == "res2"
                ? $"{block}res2net_block.blocks.{spk.Groups[3].Value}.conv.{suffix}"
                : s_speakerBlock.TryGetValue(spk.Groups[2].Value, out var part) ? $"{block}{part}.{suffix}" : null;
        }

        return null;
    }

    /// <inheritdoc/>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView g)
    {
        // The converter squeezes the pointwise convolutions' kernel axis.
        if (weight.Shape.Rank == 2 && weight.Name.StartsWith(CodecPrefix, StringComparison.Ordinal) && weight.Name.EndsWith("_proj.weight", StringComparison.Ordinal)
            && weight.Name.Contains("quantizer.", StringComparison.Ordinal))
        {
            weight = weight.As(weight.Name, new Shape(weight.Shape[0], weight.Shape[1], 1));
        }

        // f16 kernels (ggml has no bf16 convolution, and the encoder transformer's matrices are forced to f16): read as f32 like the safetensors import.
        if (weight.Type == DataType.F16 || weight.Type == DataType.BF16)
        {
            var source = weight;
            return WeightInfo.Derived(weight.Name, DataType.F32, weight.Shape, () => MemoryMarshal.AsBytes(WeightConversions.ReadFloats(source).AsSpan()).ToArray());
        }

        // The speaker encoder runs in f32 (as the safetensors import, which widens its bf16 weights).
        return weight;
    }

    private static DecoderGgufMapping Decoder { get; } = new();

    private static bool HasSpeakerEncoder(GgufMetadataView g) => g.Tensor("mm.a.fc.weight") is not null;

    private static void AddEncoder(Dictionary<string, object> md, GgufMetadataView g, Func<string, int, long> dim)
    {
        int stages = Count(g, i => $"a.seanet.blk.{i}.scale_conv.weight");
        int filters = (int)dim("a.seanet.conv_in.weight", 0);
        int hidden = (int)dim("a.seanet.conv_out.weight", 0);
        int codebooks = (int)dim(Enc + "quant.rest.codebook.weight", 0) + 1;
        md[Codec + "sample_rate"] = SampleRate;
        md[Codec + "frame_rate"] = FrameRate;
        md[Codec + "hidden_size"] = hidden;
        md[Codec + "num_filters"] = filters;
        md[Codec + "kernel_size"] = (int)dim("a.seanet.conv_in.weight", 2);
        md[Codec + "last_kernel_size"] = (int)dim("a.seanet.conv_out.weight", 2);
        md[Codec + "residual_kernel_size"] = (int)dim("a.seanet.blk.0.res_conv1.weight", 2);
        md[Codec + "dilation_growth_rate"] = 2;
        md[Codec + "residual_layers"] = 1;
        md[Codec + "compress"] = (int)(dim("a.seanet.blk.0.res_conv1.weight", 1) / dim("a.seanet.blk.0.res_conv1.weight", 0));

        // Stage s's strided convolution has a kernel of twice its ratio; the stages run in reverse ratio order.
        md[Codec + "upsampling_ratios"] = Enumerable.Range(0, stages).Reverse().Select(s => dim($"a.seanet.blk.{s}.scale_conv.weight", 2) / 2).ToArray();
        md[Codec + "codebook_size"] = (int)dim(Enc + "quant.first.codebook.weight", 0);
        md[Codec + "codebook_dim"] = (int)dim(Enc + "quant.first.codebook.weight", 1);
        md[Codec + "semantic_codebooks"] = 1;
        md[Codec + "codebook_count"] = codebooks;
        md[Codec + "default_codebooks"] = codebooks;
        md[Codec + "transformer.layers"] = Count(g, i => $"{Enc}tfm.blk.{i}.ln1.weight");
        md[Codec + "transformer.heads"] = hidden / EncoderHeadDim;
        md[Codec + "transformer.head_dim"] = EncoderHeadDim;
        md[Codec + "transformer.norm_eps"] = NormEps;
        md[Codec + "transformer.sliding_window"] = EncoderWindow;
        md[Codec + "transformer.activation"] = "gelu";
        md[Codec + "transformer.rope_base"] = RopeBase;
    }

    private static void AddSpeakerEncoder(Dictionary<string, object> md, GgufMetadataView g, Func<string, int, long> dim)
    {
        string k = Architecture_ + ".speaker_encoder.";
        int blocks = Count(g, i => $"a.blk.{i + 1}.conv_pw1.weight");
        md[k + "mel_bins"] = Int(g, "clip.audio.num_mel_bins");
        md[k + "embedding"] = (int)dim("mm.a.fc.weight", 0);
        md[k + "channels"] = new[] { (int)dim("a.conv1d.0.weight", 0) }.Concat(Enumerable.Range(1, blocks).Select(b => (int)dim($"a.blk.{b}.conv_pw2.weight", 0)))
            .Append((int)dim("a.conv_out.weight", 0)).ToArray();
        md[k + "kernels"] = new[] { (int)dim("a.conv1d.0.weight", 2) }.Concat(Enumerable.Range(1, blocks).Select(b => (int)dim($"a.blk.{b}.res2.0.weight", 2)))
            .Append((int)dim("a.conv_out.weight", 2)).ToArray();
        md[k + "dilations"] = s_speakerDilations;
        md[k + "attention_channels"] = (int)dim("a.asp_tdnn.weight", 0);
        md[k + "res2net_scale"] = Count(g, i => $"a.blk.1.res2.{i}.weight") + 1;
        md[k + "se_channels"] = (int)dim("a.blk.1.se_conv1.weight", 0);
        md[k + "sample_rate"] = SampleRate;
        md[k + "fft_size"] = SpeakerFftSize;
        md[k + "hop_length"] = SpeakerHopLength;
    }

    // The items of a stacked tensor [n, rows, width] as [rows, width] weights.
    private static List<WeightInfo> Stack(WeightInfo tensor, Func<int, string> name)
    {
        var item = new Shape(tensor.Shape[1], tensor.Shape[2]);
        return [.. Enumerable.Range(0, (int)tensor.Shape[0].Fixed).Select(i => tensor.RowSlice(name(i), i, 1).As(name(i), item))];
    }

    // The vocoder by its index in the codec's decoder.decoder: entry = 0, block b = b + 1 (block.0 the snake, block.1 the transposed convolution, block.2-4 the
    // residual units), the last snake = stages + 1, the output convolution = stages + 2. Folded snake parameters keep their folded form.
    private static string? VocoderName(Match m, int stages)
    {
        const string p = CodecPrefix + "decoder.decoder.";
        string suffix = m.Groups[6].Value;
        string Snake(string stem) => suffix switch
        {
            "alpha" => stem + ".alpha_exp",
            "beta" => stem + ".beta_inverse",
            _ => throw new InvalidDataException($"Qwen3-TTS gen projector: unexpected snake parameter '{suffix}'."),
        };

        if (m.Groups[1].Value == "post_snake")
        {
            return Snake($"{p}{stages + 1}");
        }

        if (m.Groups[1].Value == "post_conv")
        {
            return $"{p}{stages + 2}.{suffix}";
        }

        string block = $"{p}{int.Parse(m.Groups[2].Value, CultureInfo.InvariantCulture) + 1}.block";
        string part = m.Groups[5].Success ? m.Groups[5].Value : m.Groups[3].Value;
        if (part == "snake")
        {
            return Snake(block + ".0");
        }

        if (part == "conv")
        {
            return $"{block}.1.{suffix}";
        }

        string unit = $"{block}.{int.Parse(m.Groups[4].Value, CultureInfo.InvariantCulture) + 2}";
        return part switch
        {
            "act1" or "act2" => Snake($"{unit}.{part}"),
            "conv1" or "conv2" => $"{unit}.{part}.{suffix}",
            _ => null,
        };
    }

    // The Mimi encoder's SEANet by its index in encoder.layers: conv_in = 0, stage s's residual block = 3s + 1 (block.1 / block.3), its strided convolution = 3s + 3,
    // conv_out = 3 · stages + 2.
    private static string? SeanetName(Match m, int stages)
    {
        const string p = CodecPrefix + "encoder.layers.";
        string suffix = m.Groups[4].Value;
        if (m.Groups[1].Value == "conv_in")
        {
            return $"{p}0.{suffix}";
        }

        if (m.Groups[1].Value == "conv_out")
        {
            return $"{p}{(3 * stages) + 2}.{suffix}";
        }

        int stage = int.Parse(m.Groups[2].Value, CultureInfo.InvariantCulture);
        return m.Groups[3].Value switch
        {
            "res_conv1" => $"{p}{(3 * stage) + 1}.block.1.{suffix}",
            "res_conv2" => $"{p}{(3 * stage) + 1}.block.3.{suffix}",
            "scale_conv" => $"{p}{(3 * stage) + 3}.{suffix}",
            _ => null,
        };
    }

    private static int Int(GgufMetadataView g, string key)
        => Convert.ToInt32(g.All.GetValueOrDefault(key) ?? throw new NotSupportedException($"The Qwen3-TTS gen projector lacks '{key}'."), CultureInfo.InvariantCulture);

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

    [GeneratedRegex(@"^a\.gen\.code\.blk\.(\d+)\.([a-z_0-9]+)\.(weight|bias)$", RegexOptions.CultureInvariant)]
    private static partial Regex CodeLayer();

    [GeneratedRegex(@"^a\.gen\.wav\.tfm\.blk\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex WavLayer();

    [GeneratedRegex(@"^a\.gen\.wav\.up\.blk\.(\d+)\.([a-z_0-9]+)(?:\.(weight|bias))?$", RegexOptions.CultureInvariant)]
    private static partial Regex Upsample();

    [GeneratedRegex(@"^a\.gen\.wav\.dac\.(post_snake|post_conv|blk\.(\d+)\.(snake|conv|res\.(\d+)\.(act1|act2|conv1|conv2)))\.(weight|bias|alpha|beta)$", RegexOptions.CultureInvariant)]
    private static partial Regex Vocoder();

    [GeneratedRegex(@"^a\.seanet\.(conv_in|conv_out|blk\.(\d+)\.(scale_conv|res_conv1|res_conv2))\.(weight|bias)$", RegexOptions.CultureInvariant)]
    private static partial Regex Seanet();

    [GeneratedRegex(@"^a\.gen\.enc\.tfm\.blk\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex EncoderLayer();

    [GeneratedRegex(@"^a\.blk\.(\d+)\.(res2|se_conv1|se_conv2|conv_pw1|conv_pw2)(?:\.(\d+))?\.(weight|bias)$", RegexOptions.CultureInvariant)]
    private static partial Regex SpeakerBlock();
}
