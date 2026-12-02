using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Inkling 2's own DSpark drafter (#918; vLLM <c>models/inkling2/nvidia/dspark.py</c>, exllamav3 <c>inkling2_loop_mtp.py</c>): config
/// <c>mtp_config</c> in the target's config.json, tensors in <c>mtp.safetensors</c> beside the target's shards (vLLM's form) or bundled at the top
/// level of the target's checkpoint (turboderp's EXL3 <c>sc_*</c> branches, see <see cref="Inkling2HfMapping.IsBundledDrafterTensor"/>) →
/// canonical <c>dflash</c> with per-layer context and the gated Markov head over the target features (the description of llama.cpp's
/// <c>Inkling2DSparkModel</c> conversion, which <c>DflashGgufMapping</c> reads).
/// </summary>
/// <remarks>
/// <para>
/// Opened as <c>&lt;target folder&gt;/mtp.safetensors</c> (<see cref="DrafterFile"/>): the file itself in vLLM's form, or the same path when the
/// drafter is bundled into the shards and no such file exists. The draft layers' <c>fuse_weight</c> rows (one per layer, the last for the
/// Markov head) become softmax tap mixes (<c>layers.N.context.mix</c>, <c>markov.context_mix</c>), <c>dflare_norm</c> their norms,
/// <c>k_proj_ctx</c> / <c>v_proj_ctx</c> / <c>k_norm_ctx</c> the context projections, the one <c>mask_embed</c> the mask embedding of every block
/// position, <c>rnn_proj</c> the gated head's joint projection ([state, w1[previous], hidden, taps]).
/// </para>
/// <para>
/// The <c>rnn_hidden</c> head adds <c>hidden_out</c>(tanh(out)) + bias to the block row's hidden state before the target's LM head; the LM head
/// is linear, so that is the Markov logit bias <c>markov.w2</c> = unembed · hidden_out (bias unembed · b), folded at first read over the
/// unpadded vocabulary, as llama.cpp's converter does. The target's <c>embed_norm</c> normalizes the anchor's embedding. Sliding layers see
/// <c>sliding_window_size</c> positions before the anchor (window + 1 as llama.cpp counts it); the anchor row predicts nothing.
/// </para>
/// </remarks>
internal static class Inkling2DsparkHfMapping
{
    /// <summary>The drafter's file name in vLLM's form, and the path that opens a bundled drafter.</summary>
    public const string DrafterFile = "mtp.safetensors";

    private const string Arch = "dflash.";

    /// <summary>The <c>mtp_config</c> object of an Inkling 2 config, or null.</summary>
    public static JsonElement? MtpConfig(HfConfig c)
        => c.ModelType is "inkling2_loop" or "inkling2_loop_text" or "inkling2" or "inkling2_text"
           && c.Get("mtp_config") is { ValueKind: JsonValueKind.Object } mtp ? mtp : null;

    /// <summary>The target's layer visits: layers, plus the loop core's for every pass after the first.</summary>
    private static int Visits(HfConfig c)
    {
        int visits = c.Int("num_hidden_layers");
        if (c.Get("loop_config") is { ValueKind: JsonValueKind.Object } loop)
        {
            int start = loop.TryGetProperty("core_start", out var s) ? s.GetInt32() : 6;
            int end = loop.TryGetProperty("core_end", out var e) ? e.GetInt32() : 18;
            int passes = loop.TryGetProperty("num_passes", out var p) ? p.GetInt32() : 3;
            visits += (passes - 1) * (end - start);
        }

        return visits;
    }

    private static int Int(JsonElement mtp, string key)
        => mtp.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32()
            : throw new InvalidDataException($"inkling2 drafter: mtp_config.{key} is missing.");

    private static int[] Ints(JsonElement mtp, string key)
        => mtp.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Array ? [.. v.EnumerateArray().Select(e => e.GetInt32())] : [];

    /// <summary>Reasons the drafter cannot be read (vLLM's and llama.cpp's checks).</summary>
    public static IEnumerable<string> Validate(HfConfig c)
    {
        if (MtpConfig(c) is not { } mtp)
        {
            yield return "The Inkling 2 checkpoint has no mtp_config (no DSpark drafter).";
            yield break;
        }

        if (mtp.TryGetProperty("markov_head_type", out var type) && type.GetString() != "rnn_hidden")
        {
            yield return $"Inkling 2 drafter: Markov head type '{type.GetString()}' is not supported (only 'rnn_hidden').";
        }

        if ((mtp.TryGetProperty("q_bias", out var qb) && qb.ValueKind == JsonValueKind.True) || (mtp.TryGetProperty("o_bias", out var ob) && ob.ValueKind == JsonValueKind.True))
        {
            yield return "Inkling 2 drafter: projections with a bias (q_bias / o_bias) are not supported.";
        }

        if (!mtp.TryGetProperty("hidden_size", out var hidden) || hidden.GetInt32() != c.Int("hidden_size"))
        {
            yield return "Inkling 2 drafter: its hidden size differs from the target's.";
        }

        var ids = Ints(mtp, "target_layer_ids");
        int visits = Visits(c);
        if (ids.Length < 2 || !ids.SequenceEqual(ids.Distinct().Order()) || ids[^1] != visits)
        {
            yield return $"Inkling 2 drafter: target_layer_ids [{string.Join(", ", ids)}] must be ascending layer visits ending at the final output ({visits}).";
        }
    }

    /// <summary>The canonical <c>dflash.*</c> hyper-parameters.</summary>
    public static Dictionary<string, object> MapHyperParameters(HfConfig c)
    {
        var mtp = MtpConfig(c) ?? throw new InvalidDataException("inkling2 drafter: mtp_config is missing.");
        int layers = Int(mtp, "num_hidden_layers");
        int headDim = Int(mtp, "head_dim");
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [Arch + "hidden_size"] = Int(mtp, "hidden_size"),
            [Arch + "layer_count"] = layers,
            [Arch + "head_count"] = Int(mtp, "num_attention_heads"),
            [Arch + "kv_head_count"] = Int(mtp, "num_key_value_heads"),
            [Arch + "head_dim"] = headDim,
            [Arch + "ffn_hidden_size"] = Int(mtp, "intermediate_size"),
            [Arch + "norm_eps"] = (float)HfMappingHelpers.NumberOr(mtp, "rms_norm_eps", 1e-6),
            [Arch + "rope.base"] = (float)HfMappingHelpers.NumberOr(mtp, "rope_theta", 10000.0),
            [Arch + "rope.dims"] = headDim,
            // Layer visits of the (looped) target, the last one its final-norm output: canonical as they are (DflashHfMapping.CanonicalTargetLayers).
            [Arch + "target_layers"] = Ints(mtp, "target_layer_ids"),
            [Arch + "block_size"] = Int(mtp, "block_size"),
            [Arch + "causal"] = false,
            [Arch + "mlp.activation"] = "silu",
            // The block's mask rows read the mask embedding; the token id is not used (llama.cpp writes 0).
            [Arch + "mask_token_id"] = 0,
            // The anchor row predicts nothing: the Markov walk starts at the first mask row.
            [Arch + "sample_from_anchor"] = false,
        };
        int window = (int)HfMappingHelpers.NumberOr(mtp, "sliding_window_size", 0);
        var local = Ints(mtp, "local_layer_ids").ToHashSet();
        if (window > 0 && local.Count > 0)
        {
            // The block sees sliding_window_size positions before the anchor: llama.cpp's window counts the anchor too.
            md[Arch + "sliding_window"] = window + 1;
            md[Arch + "sliding_layers"] = Enumerable.Range(0, layers).Select(i => local.Contains(i) ? 1 : 0).ToArray();
        }

        if (c.GetDouble("final_logit_softcapping") is { } softcap && softcap != 0)
        {
            md[Arch + "final_logit_softcap"] = (float)softcap;
        }

        if (HfMappingHelpers.OptionalNumber(mtp, "max_position_embeddings") is { } context)
        {
            md[Arch + "context_length"] = (int)context;
        }

        return md;
    }

    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["input_layernorm.weight"] = "input_norm.weight",
        ["self_attn.q_proj.weight"] = "attention.q.weight",
        ["self_attn.k_proj.weight"] = "attention.k.weight",
        ["self_attn.v_proj.weight"] = "attention.v.weight",
        ["self_attn.o_proj.weight"] = "attention.o.weight",
        ["self_attn.q_norm.weight"] = "attention.q_norm.weight",
        ["self_attn.k_norm.weight"] = "attention.k_norm.weight",
        ["self_attn.k_proj_ctx.weight"] = "attention.context_k.weight",
        ["self_attn.v_proj_ctx.weight"] = "attention.context_v.weight",
        ["self_attn.k_norm_ctx.weight"] = "attention.context_k_norm.weight",
        ["dflare_norm.weight"] = "context.norm.weight",
        ["post_attention_layernorm.weight"] = "post_attention_norm.weight",
        ["mlp.gate_proj.weight"] = "mlp.gate.weight",
        ["mlp.up_proj.weight"] = "mlp.up.weight",
        ["mlp.down_proj.weight"] = "mlp.down.weight",
    };

    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        ["norm.weight"] = "output_norm.weight",
        ["markov_head.dflare_norm.weight"] = "markov.context_norm.weight",
        ["markov_head.rnn_proj.weight"] = "markov.joint.weight",
        ["markov_head.rnn_proj.bias"] = "markov.joint.bias",
    };

    private static readonly string[] s_unembed = ["model.llm.unembed.weight", "model.language_model.unembed.weight", "lm_head.weight"];

    private static readonly string[] s_embedNorm =
        ["model.llm.embed_norm.weight", "model.language_model.embed_norm.weight", "model.language_model.embed_tokens.embed_norm.weight"];

    /// <summary>The drafter's name without vLLM's optional <c>mtp.</c> / <c>model.mtp.</c> prefix, or null for the target's tensors.</summary>
    private static string? DrafterName(string name)
    {
        string local = name.StartsWith("model.mtp.", StringComparison.Ordinal) ? name["model.mtp.".Length..]
            : name.StartsWith("mtp.", StringComparison.Ordinal) ? name["mtp.".Length..] : name;
        return Inkling2HfMapping.IsBundledDrafterTensor(local) ? local : null;
    }

    /// <summary>The canonical weights of the drafter in <paramref name="tensors"/> (the target's shards with the drafter's tensors, quantized forms resolved).</summary>
    /// <exception cref="InvalidDataException">A drafter tensor has no canonical name, or a part of the drafter or the target's unembed is missing.</exception>
    public static Dictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        var mtp = MtpConfig(c) ?? throw new InvalidDataException("inkling2 drafter: mtp_config is missing.");
        int layers = Int(mtp, "num_hidden_layers");
        int block = Int(mtp, "block_size");
        int vocab = c.Int("vocab_size");
        int unpadded = c.GetInt("unpadded_vocab_size") ?? vocab;
        var drafter = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        foreach (var (name, tensor) in tensors)
        {
            if (DrafterName(name) is { } local)
            {
                drafter[local] = tensor.ToWeightInfo();
            }
        }

        WeightInfo Need(string name) => drafter.GetValueOrDefault(name) ?? throw new InvalidDataException($"inkling2 drafter: {name} is missing.");
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        void Add(string canonical, WeightInfo w)
            => weights[canonical] = w.Shape.Rank <= 1 || canonical.EndsWith(".bias", StringComparison.Ordinal) ? HfTransforms.ToF32(w, canonical) : w.As(canonical);

        foreach (var (name, w) in drafter)
        {
            if (s_global.TryGetValue(name, out var global))
            {
                Add(global, w);
                continue;
            }

            if (name.StartsWith("layers.", StringComparison.Ordinal))
            {
                int dot = name.IndexOf('.', "layers.".Length);
                if (dot > 0 && int.Parse(name["layers.".Length..dot]) < layers && s_layer.TryGetValue(name[(dot + 1)..], out var layer))
                {
                    Add(name[..(dot + 1)] + layer, w);
                    continue;
                }
            }

            if (name is not ("fuse_weight" or "mask_embed" or "markov_head.markov_w1.weight" or "markov_head.hidden_out.weight" or "markov_head.hidden_out.bias"))
            {
                throw new InvalidDataException($"inkling2 drafter: unexpected tensor '{name}'.");
            }
        }

        // Softmax tap mixes: one row per draft layer, the last for the Markov head.
        var fuse = Need("fuse_weight");
        int taps = Ints(mtp, "target_layer_ids").Length;
        if (fuse.Shape.Rank != 2 || fuse.Shape[0].Fixed != layers + 1 || fuse.Shape[1].Fixed != taps)
        {
            throw new InvalidDataException($"inkling2 drafter: fuse_weight is {fuse.Shape}, expected [{layers + 1}, {taps}].");
        }

        var alpha = new Lazy<float[]>(() => Softmax(HfTransforms.DecodeF32(fuse), taps));
        for (int i = 0; i <= layers; i++)
        {
            int row = i;
            string name = i < layers ? $"layers.{i}.context.mix" : "markov.context_mix";
            weights[name] = WeightInfo.Derived(name, DataType.F32, new Shape(taps), () => HfTransforms.EncodeF32(alpha.Value[(row * taps)..((row + 1) * taps)]));
        }

        // The one mask embedding, for every mask row of the block.
        var mask = Need("mask_embed");
        long hidden = mask.Shape.Elements();
        weights["mask_embedding.weight"] = WeightInfo.Derived("mask_embedding.weight", DataType.F32, new Shape(block - 1, hidden), () =>
        {
            var row = HfTransforms.DecodeF32(mask);
            var all = new float[(block - 1) * hidden];
            for (int i = 0; i < block - 1; i++)
            {
                row.CopyTo(all, i * hidden);
            }

            return HfTransforms.EncodeF32(all);
        });

        // Markov rows of the unpadded vocabulary (padded tokens are never drafted).
        var w1 = Need("markov_head.markov_w1.weight");
        long rank = w1.Shape[1].Fixed;
        weights["markov.w1.weight"] = w1.Shape[0].Fixed == unpadded ? w1.As("markov.w1.weight") : RowSlice(w1, "markov.w1.weight", unpadded);

        var hiddenOut = Need("markov_head.hidden_out.weight");
        var hiddenOutBias = Need("markov_head.hidden_out.bias");
        var unembed = s_unembed.Select(n => tensors.GetValueOrDefault(n)).FirstOrDefault(t => t is not null)?.ToWeightInfo()
            ?? throw new InvalidDataException($"inkling2 drafter: the target's unembed ({s_unembed[0]}) is missing; the rnn_hidden head folds into it.");
        if (hiddenOut.Shape[0].Fixed != hidden || hiddenOut.Shape[1].Fixed != rank || unembed.Shape[1].Fixed != hidden || unembed.Shape[0].Fixed < unpadded)
        {
            throw new InvalidDataException($"inkling2 drafter: hidden_out {hiddenOut.Shape} does not fit the unembed {unembed.Shape} and Markov rank {rank}.");
        }

        var fold = new Lazy<(float[] Weight, float[] Bias)>(() => Fold(unembed, unpadded, HfTransforms.DecodeF32(hiddenOut), HfTransforms.DecodeF32(hiddenOutBias), (int)hidden, (int)rank));
        weights["markov.w2.weight"] = WeightInfo.Derived("markov.w2.weight", DataType.F32, new Shape(unpadded, rank), () => HfTransforms.EncodeF32(fold.Value.Weight));
        weights["markov.w2.bias"] = WeightInfo.Derived("markov.w2.bias", DataType.F32, new Shape(unpadded), () => HfTransforms.EncodeF32(fold.Value.Bias));

        if (s_embedNorm.Select(n => tensors.GetValueOrDefault(n)).FirstOrDefault(t => t is not null) is { } embedNorm)
        {
            weights["embedding_norm.weight"] = HfTransforms.ToF32(embedNorm.ToWeightInfo(), "embedding_norm.weight");
        }

        for (int i = 0; i < layers; i++)
        {
            if (!weights.ContainsKey($"layers.{i}.attention.context_k.weight") || !weights.ContainsKey($"layers.{i}.mlp.down.weight"))
            {
                throw new InvalidDataException($"inkling2 drafter: draft layer {i} of {layers} is missing.");
            }
        }

        return weights;
    }

    private static float[] Softmax(float[] logits, int width)
    {
        var result = new float[logits.Length];
        for (int r = 0; r < logits.Length; r += width)
        {
            double max = double.NegativeInfinity;
            for (int i = 0; i < width; i++)
            {
                max = Math.Max(max, logits[r + i]);
            }

            double sum = 0;
            for (int i = 0; i < width; i++)
            {
                sum += Math.Exp(logits[r + i] - max);
            }

            for (int i = 0; i < width; i++)
            {
                result[r + i] = (float)(Math.Exp(logits[r + i] - max) / sum);
            }
        }

        return result;
    }

    /// <summary>The first <paramref name="rows"/> rows of a two-dimensional weight (same storage type), read lazily.</summary>
    private static WeightInfo RowSlice(WeightInfo w, string name, long rows)
    {
        long rowBytes = w.Type.ByteSize(w.Shape[1].Fixed);
        return WeightInfo.Derived(name, w.Type, new Shape(rows, w.Shape[1]), () =>
        {
            var bytes = new byte[rows * rowBytes];
            w.Source.Read(0, bytes);
            return bytes;
        });
    }

    /// <summary>
    /// markov.w2 = unembed[:vocab] · hidden_out [vocab, rank] and its bias unembed[:vocab] · b [vocab] (f32 sums per vector lane, added in f64;
    /// llama.cpp folds in f64): the Markov head's correction of the hidden state through the target's LM head.
    /// </summary>
    private static (float[] Weight, float[] Bias) Fold(WeightInfo unembed, int vocab, float[] hiddenOut, float[] bias, int hidden, int rank)
    {
        // hidden_out [H, rank] → columns [rank, H] for contiguous dot products.
        var columns = new float[rank * hidden];
        for (int h = 0; h < hidden; h++)
        {
            for (int j = 0; j < rank; j++)
            {
                columns[(j * hidden) + h] = hiddenOut[(h * rank) + j];
            }
        }

        var weight = new float[(long)vocab * rank];
        var foldedBias = new float[vocab];
        const int ChunkRows = 1024;
        int chunks = (vocab + ChunkRows - 1) / ChunkRows;
        Parallel.For(0, chunks, chunk =>
        {
            int first = chunk * ChunkRows;
            int count = Math.Min(ChunkRows, vocab - first);
            var rows = ReadRows(unembed, first, count, hidden);
            for (int v = 0; v < count; v++)
            {
                var x = rows.AsSpan(v * hidden, hidden);
                long o = (long)(first + v) * rank;
                for (int j = 0; j < rank; j++)
                {
                    weight[o + j] = (float)Dot(x, columns.AsSpan(j * hidden, hidden));
                }

                foldedBias[first + v] = (float)Dot(x, bias);
            }
        });

        return (weight, foldedBias);
    }

    private static double Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int n = a.Length;
        int lanes = Vector<float>.Count;
        var acc = Vector<float>.Zero;
        int i = 0;
        for (; i + lanes <= n; i += lanes)
        {
            acc += new Vector<float>(a[i..]) * new Vector<float>(b[i..]);
        }

        double sum = Vector.Sum(acc);
        for (; i < n; i++)
        {
            sum += (double)a[i] * b[i];
        }

        return sum;
    }

    /// <summary>Rows [first, first + count) of an f32 / f16 / bf16 weight [rows, width] as floats.</summary>
    private static float[] ReadRows(WeightInfo w, int first, int count, int width)
    {
        var values = new float[count * width];
        if (w.Type == DataType.F32)
        {
            w.Source.Read((long)first * width * sizeof(float), MemoryMarshal.AsBytes(values.AsSpan()));
            return values;
        }

        if (w.Type != DataType.F16 && w.Type != DataType.BF16)
        {
            throw new NotSupportedException($"inkling2 drafter: the target's unembed is {w.Type}; folding the rnn_hidden head needs f32, f16 or bf16.");
        }

        var raw = new ushort[values.Length];
        w.Source.Read((long)first * width * sizeof(ushort), MemoryMarshal.AsBytes(raw.AsSpan()));
        bool f16 = w.Type == DataType.F16;
        for (int i = 0; i < raw.Length; i++)
        {
            values[i] = f16 ? (float)BitConverter.UInt16BitsToHalf(raw[i]) : BitConverter.Int32BitsToSingle(raw[i] << 16);
        }

        return values;
    }
}
