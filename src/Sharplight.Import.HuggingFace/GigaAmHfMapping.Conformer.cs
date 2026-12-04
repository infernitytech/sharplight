using System.Buffers.Binary;
using System.Text.Json;
using Sharplight.Audio;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// GigaAM-v3's single-head checkpoints (<c>cfg.encoder</c> a <c>ConformerEncoder</c>, <c>cfg.head</c> / <c>cfg.decoding</c>; the revisions
/// <c>e2e_rnnt</c> (main), <c>e2e_ctc</c>, <c>rnnt</c> and <c>ctc</c> of ai-sage/GigaAM-v3) → <c>conformer_asr</c> with the FastConformer encoder
/// (<c>ConformerEncoder</c>): a stack of strided 1-D convolutions over the log-mel frames (ReLU after each, no projection), conformer layers with
/// rotary attention (GigaAM rotates the normed input per head before the query and key projections; base <c>pos_emb_max_len</c>) and a
/// LayerNorm (or batch norm) in the convolution module.
/// </summary>
internal sealed partial class GigaAmHfMapping
{
    private static readonly Dictionary<string, string> s_conformerModules = new(StringComparer.Ordinal)
    {
        ["norm_feed_forward1"] = "ff1_norm",
        ["feed_forward1.linear1"] = "ff1.up",
        ["feed_forward1.linear2"] = "ff1.down",
        ["norm_self_att"] = "attention_norm",
        ["self_attn.linear_q"] = "attention.q",
        ["self_attn.linear_k"] = "attention.k",
        ["self_attn.linear_v"] = "attention.v",
        ["self_attn.linear_out"] = "attention.o",
        ["norm_conv"] = "conv_norm",
        ["conv.pointwise_conv1"] = "conv.pointwise1",
        ["conv.depthwise_conv"] = "conv.depthwise",
        ["conv.batch_norm"] = "conv.norm",
        ["conv.pointwise_conv2"] = "conv.pointwise2",
        ["norm_feed_forward2"] = "ff2_norm",
        ["feed_forward2.linear1"] = "ff2.up",
        ["feed_forward2.linear2"] = "ff2.down",
        ["norm_out"] = "output_norm",
    };

    [GeneratedRegex(@"^model\.encoder\.layers\.(\d+)\.(.+)\.(weight|bias|running_mean|running_var)$")]
    private static partial Regex ConformerLayerName();

    [GeneratedRegex(@"^model\.encoder\.pre_encode\.conv\.(\d+)\.(weight|bias)$")]
    private static partial Regex ConformerSubsamplingName();

    [GeneratedRegex(@"^model\.head\.decoder\.lstm\.(weight|bias)_(ih|hh)_l(\d+)$")]
    private static partial Regex ConformerLstmName();

    /// <summary>The model's Hydra tree: <c>cfg</c> (GigaAM-v4) or <c>cfg.model.cfg</c> (GigaAM-v3, the release's whole training config).</summary>
    private static bool TryCfg(HfConfig config, out JsonElement cfg)
    {
        if (!config.Root.TryGetProperty("cfg", out cfg) || cfg.ValueKind != JsonValueKind.Object)
        {
            return false;
        }

        if (cfg.TryGetProperty("model", out var model) && model.ValueKind == JsonValueKind.Object
            && model.TryGetProperty("cfg", out var nested) && nested.ValueKind == JsonValueKind.Object)
        {
            cfg = nested;
        }

        return true;
    }

    private static JsonElement Cfg(HfConfig config)
        => TryCfg(config, out var cfg) ? cfg : throw new NotSupportedException("gigaam: no cfg.");

    /// <summary>True when <paramref name="cfg"/> has GigaAM's conformer encoder (GigaAM-v3 and older).</summary>
    private static bool IsConformer(JsonElement cfg)
        => cfg.TryGetProperty("encoder", out var encoder) && Target(encoder) is var target
           && target.EndsWith("ConformerEncoder", StringComparison.Ordinal) && !target.EndsWith("ZapformerEncoder", StringComparison.Ordinal);

    /// <summary>The transcription head: <c>cfg.heads.e2e</c> (dual-head Zapformer models) or <c>cfg.head</c> (GigaAM-v3).</summary>
    private static bool TryHead(JsonElement cfg, out JsonElement head)
    {
        if (cfg.TryGetProperty("heads", out var heads) && heads.ValueKind == JsonValueKind.Object && heads.TryGetProperty(Head, out head))
        {
            return true;
        }

        return cfg.TryGetProperty("head", out head) && head.ValueKind == JsonValueKind.Object;
    }

    /// <summary>The transcription head's decoding: <c>cfg.decodings.e2e</c> or <c>cfg.decoding</c>.</summary>
    private static bool TryDecoding(JsonElement cfg, out JsonElement decoding)
    {
        if (cfg.TryGetProperty("decodings", out var decodings) && decodings.ValueKind == JsonValueKind.Object && decodings.TryGetProperty(Head, out decoding))
        {
            return true;
        }

        return cfg.TryGetProperty("decoding", out decoding) && decoding.ValueKind == JsonValueKind.Object;
    }

    /// <summary>
    /// GigaAM-v3's front end: its checkpoints store torchaudio's HTK filter bank and periodic Hann window as buffers rounded to bf16 (the
    /// release was saved in a 16-bit type), which the remote code then uses in float32, so both are rounded the same way here.
    /// </summary>
    private static Dictionary<string, IWeightSource> ConformerAttachments(int mels, int fft, int rate, double low, double? high, int window)
        => new(StringComparer.Ordinal)
        {
            ["feature-extractor/mel-filters"] = new MemoryWeightSource(() => RoundedBytes(HtkMelFilterBank.Create(mels, fft, rate, low, high))),
            ["feature-extractor/window"] = new MemoryWeightSource(() =>
            {
                var values = new float[window];
                for (int i = 0; i < window; i++)
                {
                    values[i] = (float)(0.5 - (0.5 * Math.Cos(2 * Math.PI * i / window)));
                }

                return RoundedBytes(values);
            }),
        };

    private static byte[] RoundedBytes(float[] values)
    {
        var bytes = new byte[values.Length * sizeof(float)];
        for (int i = 0; i < values.Length; i++)
        {
            float rounded = BitConverter.UInt32BitsToSingle((uint)Fp8Codec.ToBFloat16(values[i]) << 16);
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * sizeof(float)), rounded);
        }

        return bytes;
    }

    private static IEnumerable<string> ValidateConformer(JsonElement cfg, JsonElement encoder)
    {
        if (!TryHead(cfg, out var head))
        {
            yield return "gigaam: only the ASR models are supported (no head; SSL and emotion checkpoints have no transcription head).";
            yield break;
        }

        if (!Target(head).EndsWith("RNNTHead", StringComparison.Ordinal) && !Target(head).EndsWith("CTCHead", StringComparison.Ordinal))
        {
            yield return $"gigaam: unknown head {Target(head)}.";
        }

        if (head.TryGetProperty("decoder", out var decoder) && Int(decoder, "pred_rnn_layers", 1) != 1)
        {
            yield return "gigaam: only one prediction LSTM layer is supported.";
        }

        if (Str(encoder, "self_attention_model", "rotary") != "rotary")
        {
            yield return $"gigaam: only rotary conformer attention is supported (this checkpoint has '{Str(encoder, "self_attention_model", "")}').";
        }

        if (Str(encoder, "subsampling", "conv2d") != "conv1d")
        {
            yield return $"gigaam: only the conv1d subsampling of GigaAM-v3 is supported (this checkpoint has '{Str(encoder, "subsampling", "conv2d")}').";
        }

        int factor = Int(encoder, "subsampling_factor", 4);
        if (factor < 2 || (factor & (factor - 1)) != 0 || Int(encoder, "subs_kernel_size", 3) % 2 == 0)
        {
            yield return "gigaam: the subsampling factor must be a power of two and its kernel odd.";
        }
    }

    private Dictionary<string, object> ConformerHyperParameters(JsonElement cfg)
    {
        string p = Architecture + ".";
        var enc = cfg.GetProperty("encoder");
        int hidden = Int(enc, "d_model", 768);
        int convolutions = (int)Math.Round(Math.Log2(Int(enc, "subsampling_factor", 4)));
        TryHead(cfg, out var head);
        bool ctc = Target(head).EndsWith("CTCHead", StringComparison.Ordinal);
        int classes = ctc ? Int(head, "num_classes", 0) : Int(head.GetProperty("joint"), "num_classes", 0);
        var hp = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [p + "encoder.type"] = "fastconformer",
            [p + "hidden_size"] = hidden,
            [p + "encoder.layer_count"] = Int(enc, "n_layers", 16),
            [p + "encoder.attention.head_count"] = Int(enc, "n_heads", 16),
            [p + "encoder.attention.position"] = "rotary",
            [p + "encoder.position.base"] = (double)Int(enc, "pos_emb_max_len", 5000),
            [p + "encoder.subsampling.type"] = "conv1d",
            [p + "encoder.subsampling.strides"] = Enumerable.Repeat(2L, convolutions).ToArray(),
            [p + "encoder.subsampling.groups"] = Enumerable.Repeat(1L, convolutions).ToArray(),
            [p + "encoder.subsampling.activate"] = Enumerable.Repeat(true, convolutions).ToArray(),
            [p + "encoder.conv.norm"] = Str(enc, "conv_norm_type", "batch_norm") == "layer_norm" ? "layer" : "batch",
            [p + "encoder.mlp.activation"] = "silu",
            [p + "encoder.norm_eps"] = 1e-5f,
            [p + "encoder.conv.norm_eps"] = 1e-5f,
            [p + "decoder.type"] = ctc ? "ctc" : "rnnt",
            [p + "decoder.blank_id"] = classes - 1,
        };
        AddFrontEnd(hp, cfg.GetProperty("preprocessor"));
        if (!ctc)
        {
            hp[p + "decoder.layer_count"] = 1;
            hp[p + "decoder.max_symbols_per_step"] = TryDecoding(cfg, out var decoding) ? Int(decoding, "max_symbols_per_step", 10) : 10;
            hp[p + "joint.activation"] = "relu";
        }

        return hp;
    }

    private static IReadOnlyDictionary<string, WeightInfo> ConformerWeights(IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        var weights = new HfWeightCollector();
        foreach (var (name, tensor) in tensors)
        {
            var w = tensor.ToWeightInfo();
            // Skipped: the preprocessor's buffers (window, filter bank: the mel filters are an attachment) and batch-norm counters.
            if (!name.StartsWith("model.", StringComparison.Ordinal) || name.StartsWith("model.preprocessor.", StringComparison.Ordinal)
                || name.EndsWith(".num_batches_tracked", StringComparison.Ordinal))
            {
                continue;
            }

            if (ConformerLayerName().Match(name) is { Success: true } layer)
            {
                if (!s_conformerModules.TryGetValue(layer.Groups[2].Value, out var module))
                {
                    throw new NotSupportedException($"gigaam: tensor '{name}' has no canonical mapping.");
                }

                string suffix = layer.Groups[3].Value switch
                {
                    "running_mean" => "mean",
                    "running_var" => "variance",
                    var other => other,
                };
                string target = $"encoder.layers.{layer.Groups[1].Value}.{module}.{suffix}";
                // The pointwise convolutions are kernel-1 Conv1d [O, C, 1].
                weights.Add(w.Shape.Rank == 3 && module.StartsWith("conv.pointwise", StringComparison.Ordinal)
                    ? w.As(target, new Shape(w.Shape[0], w.Shape[1]))
                    : WeightTransforms.Plain(w, target));
            }
            else if (ConformerSubsamplingName().Match(name) is { Success: true } subsampling)
            {
                // nn.Sequential(conv, ReLU, conv, ReLU, ...): convolution i is module 2 · i.
                int index = int.Parse(subsampling.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture) / 2;
                weights.Add(WeightTransforms.Plain(w, $"encoder.subsampling.{index}.{subsampling.Groups[2].Value}"));
            }
            else if (ConformerLstmName().Match(name) is { Success: true } lstm)
            {
                string gate = lstm.Groups[2].Value == "ih" ? "input" : "hidden";
                weights.Add(WeightTransforms.Plain(w, $"decoder.lstm.{lstm.Groups[3].Value}.{gate}.{lstm.Groups[1].Value}"));
            }
            else
            {
                weights.Add(name switch
                {
                    "model.head.decoder.embed.weight" => WeightTransforms.Plain(w, "decoder.embedding.weight"),
                    "model.head.joint.enc.weight" or "model.head.joint.enc.bias" => WeightTransforms.Plain(w, "joint.encoder." + Suffix(name)),
                    "model.head.joint.pred.weight" or "model.head.joint.pred.bias" => WeightTransforms.Plain(w, "decoder.projection." + Suffix(name)),
                    "model.head.joint.joint_net.1.weight" or "model.head.joint.joint_net.1.bias" => WeightTransforms.Plain(w, "joint.output." + Suffix(name)),
                    // The CTC head is a kernel-1 Conv1d [classes, E, 1].
                    "model.head.decoder_layers.0.weight" => w.As("ctc.weight", new Shape(w.Shape[0], w.Shape[1])),
                    "model.head.decoder_layers.0.bias" => WeightTransforms.Plain(w, "ctc.bias"),
                    _ => throw new NotSupportedException($"gigaam: tensor '{name}' has no canonical mapping."),
                });
            }
        }

        return weights.Weights;
    }
}
