using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Importer for Kyutai's Moshi as released for the <c>moshi</c> PyTorch package (<c>kyutai/moshiko-pytorch-bf16</c>, <c>kyutai/moshika-pytorch-bf16</c>): a folder with
/// <c>model.safetensors</c> (the LM: a 7B temporal transformer over the sum of a text and 16 audio-codebook embeddings, and the depformer that predicts Moshi's 8 codebooks of a frame;
/// no <c>config.json</c>), the Mimi codec <c>tokenizer-*.safetensors</c> and the text tokenizer <c>tokenizer_spm_32k_3.model</c> → canonical <c>moshi</c> (documented on
/// <c>MoshiAdapter</c>). Releases with the package's <c>config.json</c> (Kyutai's delayed-streams STT models <c>kyutai/stt-1b-en_fr</c> / <c>kyutai/stt-2.6b-en</c>: no depformer,
/// <c>dep_q</c> 0, the LM reads the user's 32 Mimi codebooks and writes text) name their files and hyper-parameters there (<see cref="MoshiConfig"/>). Opens the folder or its
/// LM weights file. Without a <c>config.json</c> the hyper-parameters are those of the package's <c>loaders._lm_kwargs</c>; either way they are checked against the tensor shapes.
/// </summary>
/// <remarks>
/// The temporal transformer maps to the canonical decoder: the fused <c>in_proj_weight</c> splits into q, k and v (q and k rows reordered from Kyutai's interleaved rotary pairs to
/// rotate-half order per head), the gated MLP's <c>linear_in</c> into gate (first half) and up, the RMS norms' <c>alpha</c> become norm weights, <c>text_linear</c> is the output head
/// (and stands in for the token embedding: inputs are host-composed embedding rows). The depformer keeps its step-wise weights under <c>depth.{step}.</c>, its shared norms under
/// <c>depth.</c>. The package's attention <c>context</c> is a sliding window (<c>decoder.attention.sliding_window</c>: keys less than <c>context</c> frames back,
/// as <c>StreamingMultiheadAttention</c>'s <c>0 &lt;= pos_q - pos_k &lt; context</c>), so sessions with window-sized rings run without a frame limit (#872). The
/// quantized checkpoints (<c>model.q8.safetensors</c>) and the conditioned / cross-attending models on the same code (Kyutai TTS, Hibiki) are not covered.
/// </remarks>
public sealed partial class MoshiImporter : IModelImporter
{
    /// <summary>The format id.</summary>
    public const string FormatName = "moshi";

    private const string WeightsFile = "model.safetensors";
    private const string TextTokenizerFile = "tokenizer_spm_32k_3.model";
    private const string Marker = "depformer_text_emb.weight";
    private const int HeadDim = 128;
    private const int DepthHeadDim = 64;
    private const int Context = 3000;
    private const int SessionFrames = 3000;
    private const float RopeBase = 10000f;
    private const float NormEps = 1e-8f;

    /// <inheritdoc/>
    public string Format => FormatName;

    /// <inheritdoc/>
    public int Priority => 20;

    /// <inheritdoc/>
    public bool CanOpen(string path)
    {
        try
        {
            return Locate(path) is not null;
        }
        catch (IOException)
        {
            return false;
        }
        catch (InvalidDataException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>Opens a Moshi folder.</summary>
    /// <param name="path">The folder or its LM weights file.</param>
    /// <returns>The canonical source; it owns the memory-mapped files.</returns>
    /// <exception cref="NotSupportedException">The folder is not a Moshi model of a supported layout.</exception>
    public ModelSource Open(string path)
    {
        var layout = Locate(path) ?? throw new NotSupportedException(
            $"'{path}' is not a Moshi model folder (the moshi package's layout: LM weights with Moshi's tensor names, a Mimi tokenizer-*.safetensors and a SentencePiece "
            + "model, and either no config.json or one with the package's lm_kwargs).");
        var owned = new List<IDisposable>();
        try
        {
            var lm = SafetensorsFile.Open(layout.Weights);
            owned.Add(lm);
            var codec = SafetensorsFile.Open(layout.Codec);
            owned.Add(codec);
            var metadata = HyperParameters(lm.Tensors, layout.Config);
            var collector = new HfWeightCollector();
            MapLm(collector, lm.Tensors, (int)metadata[FormatName + ".depformer.steps"]);
            var codecCollector = new HfWeightCollector();
            MapMimi(codecCollector, codec.Tensors);
            foreach (var (name, w) in codecCollector.Weights)
            {
                collector.Add(w.As("codec." + name));
            }

            AddTokenizer(metadata, layout.Tokenizer);
            metadata[CanonicalKeys.Architecture] = FormatName;
            metadata[CanonicalKeys.Name] = Path.GetFileName(layout.Folder.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
            return new ModelSource
            {
                Format = FormatName,
                Architecture = FormatName,
                Metadata = metadata,
                Weights = new Dictionary<string, WeightInfo>(collector.Weights, StringComparer.Ordinal),
                OwnedResources = owned,
                Path = layout.Folder,
            };
        }
        catch
        {
            foreach (var resource in owned)
            {
                resource.Dispose();
            }

            throw;
        }
    }

    // The files of a Moshi folder: the moshiko / moshika release (no config.json: the package's default names) or a release with the package's config.json
    // (Kyutai's delayed-streams models: lm_kwargs plus moshi_name / mimi_name / tokenizer_name and model_type, as loaders.CheckpointInfo reads it).
    private sealed record Layout(string Folder, string Weights, string Codec, string Tokenizer, MoshiConfig? Config);

    // The folder's layout, or null when the path is not a Moshi model.
    private static Layout? Locate(string path)
    {
        string? folder = File.Exists(path) && path.EndsWith(".safetensors", StringComparison.Ordinal) ? Path.GetDirectoryName(Path.GetFullPath(path))
            : Directory.Exists(path) ? path : null;
        if (folder is null)
        {
            return null;
        }

        MoshiConfig? config = null;
        string configFile = Path.Combine(folder, "config.json");
        if (File.Exists(configFile))
        {
            config = MoshiConfig.TryRead(configFile);
            if (config is null)
            {
                return null;
            }
        }

        string weights = Path.Combine(folder, config?.String("moshi_name") ?? WeightsFile);
        string tokenizer = Path.Combine(folder, config?.String("tokenizer_name") ?? TextTokenizerFile);
        string? codec = config?.String("mimi_name") is { } mimi ? Path.Combine(folder, mimi)
            : Directory.EnumerateFiles(folder, "tokenizer-*.safetensors").Order(StringComparer.Ordinal).FirstOrDefault();
        if (File.Exists(path) && !string.Equals(Path.GetFullPath(path), Path.GetFullPath(weights), StringComparison.Ordinal))
        {
            return null;
        }

        if (!File.Exists(weights) || !File.Exists(tokenizer) || codec is null || !File.Exists(codec))
        {
            return null;
        }

        using var file = SafetensorsFile.Open(weights);
        bool lm = file.Tensors.ContainsKey("text_emb.weight") && file.Tensors.ContainsKey("text_linear.weight") && file.Tensors.ContainsKey("emb.0.weight");
        return lm && (config is not null || file.Tensors.ContainsKey(Marker)) ? new Layout(folder, weights, codec, tokenizer, config) : null;
    }

    // The hyper-parameters: config.json's lm_kwargs where the release has one (else the package's loaders._lm_kwargs, Moshi 7B's), checked against the tensor shapes.
    private static Dictionary<string, object> HyperParameters(IReadOnlyDictionary<string, SafetensorsTensor> t, MoshiConfig? config)
    {
        long Dim(string name, int axis) => t.TryGetValue(name, out var x) ? x.Shape[axis] : throw new NotSupportedException($"Moshi: the tensor '{name}' is missing.");
        int Count(Regex pattern) => t.Keys.Select(k => pattern.Match(k)).Where(m => m.Success).Select(m => m.Groups[1].Value).Distinct().Count();
        void Check(bool condition, string what)
        {
            if (!condition)
            {
                throw new NotSupportedException($"Moshi: {what}.");
            }
        }

        if (t.ContainsKey("transformer.layers.0.cross_attention.in_proj_weight") || t.Keys.Any(k => k.StartsWith("condition_provider.", StringComparison.Ordinal))
            || t.ContainsKey("depformer.layers.0.self_attn.in_proj.lora_A.weight") || config?.Bool("cross_attention") == true || config?.HasEntries("conditioners") == true)
        {
            throw new NotSupportedException("Moshi: conditioned or cross-attending variants (Kyutai TTS, Hibiki) are not supported yet.");
        }

        int hidden = (int)Dim("text_emb.weight", 1);
        int textCard = (int)Dim("text_linear.weight", 0);
        int card = (int)Dim("emb.0.weight", 0) - 1;
        int audioStreams = Count(AudioEmbedding());
        int depSteps = Count(DepthHead());
        int layers = Count(MainLayer());
        int ffn = (int)Dim("transformer.layers.0.gating.linear_out.weight", 1);
        int heads = config?.Int("num_heads") ?? (hidden / HeadDim);
        int context = config?.Int("context") ?? Context;
        string norm = config?.String("norm") ?? "rms_norm_f32";
        Check(Dim("text_emb.weight", 0) == textCard + 1, "the text embedding must have the text vocabulary plus the initial token");
        Check(config is null || (config.Int("dim") == hidden && config.Int("text_card") == textCard && config.Int("card") == card && config.Int("n_q") == audioStreams
            && (config.Int("dep_q") ?? 0) == depSteps && (config.Int("num_layers") ?? layers) == layers), "config.json's dim / text_card / card / n_q / dep_q / num_layers disagree with the tensors");
        Check(hidden % heads == 0 && context > 0, "the head count must divide the width");
        Check(config is null || ((config.String("positional_embedding") ?? "rope") == "rope" && (config.String("gating") ?? "silu") == "silu"
            && config.Bool("causal") != false && config.Bool("bias_proj") != true && config.Bool("norm_emb") != true && config.Value("layer_scale") is null
            && config.Value("text_card_out") is null && config.Bool("demux_second_stream") != true && config.Value("depformer_weights_per_step_schedule") is null
            && config.Value("depformer_low_rank_embeddings") is null && (config.Int("extra_heads_num_heads") ?? 0) == 0),
            "only causal rotary transformers with SiLU gating, no biases, layer scales, second text stream, step schedule, low-rank depformer embeddings or extra heads are supported");
        Check(norm is "rms_norm_f32" or "rms_norm", $"norm '{norm}' is not supported (rms_norm_f32 or rms_norm)");
        if (depSteps > 0)
        {
            int depHiddenCheck = (int)Dim("depformer_text_emb.weight", 1);
            Check(Dim("linears.0.weight", 0) == card && Dim("depformer.layers.0.self_attn.in_proj_weight", 0) == 3L * depHiddenCheck * depSteps
                && config?.Bool("depformer_weights_per_step") != false && config?.Bool("depformer_multi_linear") != false,
                "only depformers with one weight set and input projection per step are supported");
        }

        Check(depSteps == 0 || audioStreams == 2 * depSteps, "only the Moshi layout (text + the model's and the user's codebooks) or input-only codebooks (dep_q = 0) are supported");

        // The delays: config.json's, else the package's _lm_kwargs (text and both semantic codebooks 0, the acoustic codebooks 1).
        int[] delays;
        if (config?.IntArray("delays") is { } configured)
        {
            Check(configured.Length == audioStreams + 1 && configured.All(v => v >= 0), $"config.json's delays must have {audioStreams + 1} entries");
            delays = configured;
        }
        else
        {
            Check(depSteps > 0, "a model without a depformer needs config.json's delays");
            delays = new int[1 + audioStreams];
            for (int s = 0; s < audioStreams; s++)
            {
                delays[1 + s] = s % depSteps == 0 ? 0 : 1;
            }
        }

        // The package's attention context is a sliding window (keys up to context - 1 frames back); sessions hold SessionFrames frames.
        int sessionFrames = Math.Max(context, SessionFrames);
        int dep = depSteps;
        var gen = config?.Object("lm_gen_config");
        var stt = config?.Object("stt_config");
        string d = "decoder.";
        string a = FormatName + ".";
        string m = a + "codec.";
        var ratios = new long[] { 8, 6, 5, 4 };

        var result = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [d + "layer_count"] = layers,
            [d + "hidden_size"] = hidden,
            [d + "ffn_hidden_size"] = ffn,
            [d + "norm_eps"] = norm == "rms_norm" ? 1e-5f : NormEps,
            [d + "attention.head_count"] = heads,
            [d + "attention.kv_head_count"] = heads,
            [d + "attention.head_dim"] = hidden / heads,
            [d + "attention.sliding_window"] = context,
            [d + "rope.dim"] = hidden / heads,
            [d + "rope.base"] = config?.Float("max_period") ?? RopeBase,
            [d + "rope.style"] = "neox",
            [d + "mlp.activation"] = "silu",
            [d + "context_length"] = sessionFrames,
            [a + "text_card"] = textCard,
            [a + "card"] = card,
            [a + "audio_streams"] = audioStreams,
            [a + "delays"] = delays,
            [a + "text_padding_id"] = config?.Int("existing_text_padding_id") ?? 3,
            [a + "end_of_text_padding_id"] = 0,
            [a + "model_type"] = config?.String("model_type") ?? "moshi",
            [a + "depformer.steps"] = depSteps,
            [a + "sampling.temperature"] = gen?.Float("temp") ?? 0.8f,
            [a + "sampling.top_k"] = (float)(gen?.Int("top_k") ?? 250),
            [a + "sampling.text_temperature"] = gen?.Float("temp_text") ?? gen?.Float("text_temp") ?? 0.7f,
            [a + "sampling.text_top_k"] = (float)(gen?.Int("top_k_text") ?? 25),
            [m + "sample_rate"] = 24000,
            [m + "frame_rate"] = 12.5f,
            [m + "hidden_size"] = 512,
            [m + "num_filters"] = 64,
            [m + "kernel_size"] = 7,
            [m + "last_kernel_size"] = 3,
            [m + "residual_kernel_size"] = 3,
            [m + "dilation_growth_rate"] = 2,
            [m + "residual_layers"] = 1,
            [m + "compress"] = 2,
            [m + "upsampling_ratios"] = ratios,
            [m + "codebook_size"] = card,
            [m + "codebook_dim"] = 256,
            [m + "semantic_codebooks"] = 1,
            [m + "codebook_count"] = 32,
            [m + "default_codebooks"] = Math.Max(dep, audioStreams - dep),
            [m + "transformer.layers"] = 8,
            [m + "transformer.heads"] = 8,
            [m + "transformer.head_dim"] = 64,
            [m + "transformer.norm_eps"] = 1e-5f,
            [m + "transformer.sliding_window"] = 250,
            [m + "transformer.activation"] = "gelu",
            [m + "transformer.rope_base"] = RopeBase,
            [m + "transformer.rope_style"] = "normal",
        };
        if (depSteps > 0)
        {
            int depHidden = (int)Dim("depformer_text_emb.weight", 1);
            int depHeads = config?.Int("depformer_num_heads") ?? (depHidden / DepthHeadDim);
            result[a + "depformer.hidden_size"] = depHidden;
            result[a + "depformer.layer_count"] = Count(DepthLayer());
            result[a + "depformer.head_count"] = depHeads;
            result[a + "depformer.ffn_hidden_size"] = (int)Dim("depformer.layers.0.gating.0.linear_out.weight", 1);
            result[a + "depformer.norm_eps"] = norm == "rms_norm" ? 1e-5f : NormEps;
            Check(depHidden % depHeads == 0 && (config?.String("depformer_pos_emb") ?? "none") == "none", "the depformer must have no positional embedding");
        }

        if (stt is not null)
        {
            // delayed-streams-modeling's defaults where stt_config leaves them out (scripts/stt_from_file_pytorch.py).
            result[a + "stt.audio_delay_seconds"] = stt.Float("audio_delay_seconds") ?? 5f;
            result[a + "stt.silence_prefix_seconds"] = stt.Float("audio_silence_prefix_seconds") ?? 1f;
        }

        return result;
    }

    private static void MapLm(HfWeightCollector collector, IReadOnlyDictionary<string, SafetensorsTensor> tensors, int steps)
    {
        string a = FormatName + ".";
        foreach (var (name, tensor) in tensors)
        {
            var w = tensor.ToWeightInfo();
            Match match;
            if (name == "text_emb.weight")
            {
                collector.Add(w.As(a + "text_embedding.weight"));
            }
            else if (name == "text_linear.weight")
            {
                collector.Add(w.As("lm_head.weight"));
                collector.Add(w.As("token_embedding.weight"));
            }
            else if (name == "out_norm.alpha")
            {
                collector.Add(Norm(w, "output_norm.weight"));
            }
            else if ((match = AudioEmbedding().Match(name)).Success)
            {
                collector.Add(w.As($"{a}audio_embedding.{match.Groups[1].Value}.weight"));
            }
            else if ((match = MainTensor().Match(name)).Success)
            {
                string p = $"layers.{match.Groups[1].Value}.";
                switch (match.Groups[2].Value)
                {
                    case "norm1.alpha":
                        collector.Add(Norm(w, p + "input_norm.weight"));
                        break;
                    case "norm2.alpha":
                        collector.Add(Norm(w, p + "post_attention_norm.weight"));
                        break;
                    case "self_attn.in_proj_weight":
                        AddAttention(collector, w, p, HeadDim, rotary: true);
                        break;
                    case "self_attn.out_proj.weight":
                        collector.Add(w.As(p + "attention.o.weight"));
                        break;
                    case "gating.linear_in.weight":
                        AddGating(collector, w, p);
                        break;
                    case "gating.linear_out.weight":
                        collector.Add(w.As(p + "mlp.down.weight"));
                        break;
                    default:
                        collector.AddUnmapped(name);
                        break;
                }
            }
            else if (name == "depformer_text_emb.weight")
            {
                collector.Add(HfTransforms.ToF32(w, "depth.text_embedding.weight"));
            }
            else if ((match = DepthEmbedding().Match(name)).Success)
            {
                // depformer_emb[k] embeds codebook k, the input of step k + 1.
                collector.Add(HfTransforms.ToF32(w, $"depth.{int.Parse(match.Groups[1].Value, CultureInfo.InvariantCulture) + 1}.embedding.weight"));
            }
            else if ((match = DepthInput().Match(name)).Success)
            {
                collector.Add(w.As($"depth.{match.Groups[1].Value}.input.weight"));
            }
            else if ((match = DepthHead().Match(name)).Success)
            {
                collector.Add(w.As($"depth.{match.Groups[1].Value}.head.weight"));
            }
            else if ((match = DepthTensor().Match(name)).Success)
            {
                string layer = match.Groups[1].Value;
                string rest = match.Groups[2].Value;
                if (rest == "norm1.alpha")
                {
                    collector.Add(Norm(w, $"depth.layers.{layer}.input_norm.weight"));
                }
                else if (rest == "norm2.alpha")
                {
                    collector.Add(Norm(w, $"depth.layers.{layer}.post_attention_norm.weight"));
                }
                else if (rest is "self_attn.in_proj_weight" or "self_attn.out_proj.weight")
                {
                    long rows = w.Shape[0].Fixed / steps;
                    for (int k = 0; k < steps; k++)
                    {
                        string p = $"depth.{k}.layers.{layer}.";
                        var slice = w.RowSlice($"{w.Name}[{k}]", k * rows, rows);
                        if (rest == "self_attn.in_proj_weight")
                        {
                            AddAttention(collector, slice, p, DepthHeadDim, rotary: false);
                        }
                        else
                        {
                            collector.Add(slice.As(p + "attention.o.weight"));
                        }
                    }
                }
                else if (DepthGating().Match(rest) is { Success: true } gating)
                {
                    string p = $"depth.{gating.Groups[1].Value}.layers.{layer}.";
                    if (gating.Groups[2].Value == "in")
                    {
                        AddGating(collector, w, p);
                    }
                    else
                    {
                        collector.Add(w.As(p + "mlp.down.weight"));
                    }
                }
                else
                {
                    collector.AddUnmapped(name);
                }
            }
            else
            {
                collector.AddUnmapped(name);
            }
        }

        collector.ThrowIfUnmapped(FormatName);
    }

    // The [1, 1, width] alpha of an RMS norm as an f32 [width] norm weight.
    private static WeightInfo Norm(WeightInfo alpha, string name) => HfTransforms.ToF32(alpha, name, new Shape(alpha.Shape.Elements()));

    // The fused q / k / v rows ("(p h d)": all of q, then k, then v); q and k move from interleaved rotary pairs to rotate-half order per head.
    private static void AddAttention(HfWeightCollector collector, WeightInfo fused, string prefix, int headDim, bool rotary)
    {
        long rows = fused.Shape[0].Fixed / 3;
        var q = fused.RowSlice(prefix + "attention.q.weight", 0, rows);
        var k = fused.RowSlice(prefix + "attention.k.weight", rows, rows);
        collector.Add(rotary ? RotateHalf(q, prefix + "attention.q.weight", headDim) : q);
        collector.Add(rotary ? RotateHalf(k, prefix + "attention.k.weight", headDim) : k);
        collector.Add(fused.RowSlice(prefix + "attention.v.weight", 2 * rows, rows));
    }

    // The gated MLP's linear_in: rows [0, hidden) go through the activation (gate), rows [hidden, 2 hidden) multiply it (up).
    private static void AddGating(HfWeightCollector collector, WeightInfo fused, string prefix)
    {
        long rows = fused.Shape[0].Fixed / 2;
        collector.Add(fused.RowSlice(prefix + "mlp.gate.weight", 0, rows));
        collector.Add(fused.RowSlice(prefix + "mlp.up.weight", rows, rows));
    }

    // Per head, rows [d/2, 2] (pairs) become [2, d/2] (halves): transformers' Llama conversion permutation.
    private static WeightInfo RotateHalf(WeightInfo w, string name, int headDim)
        => WeightInfo.Derived(name, w.Type, w.Shape, () =>
        {
            long rows = w.Shape[0].Fixed;
            long rowBytes = w.Type.ByteSize(w.Shape.Elements() / rows);
            var source = new byte[rows * rowBytes];
            w.Source.Read(0, source);
            var result = new byte[source.Length];
            int half = headDim / 2;
            for (long head = 0; head < rows / headDim; head++)
            {
                for (int i = 0; i < half; i++)
                {
                    for (int c = 0; c < 2; c++)
                    {
                        long from = (head * headDim) + (2 * i) + c;
                        long to = (head * headDim) + (c * half) + i;
                        Array.Copy(source, from * rowBytes, result, to * rowBytes, rowBytes);
                    }
                }
            }

            return result;
        });

    // Kyutai's Mimi names → MimiAdapter's canonical names (encoder, quantizer and decoder).
    private static void MapMimi(HfWeightCollector collector, IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        foreach (var (name, tensor) in tensors)
        {
            var w = tensor.ToWeightInfo();
            Match match;
            if (name.EndsWith("._initialized", StringComparison.Ordinal) || name.EndsWith(".cluster_usage", StringComparison.Ordinal))
            {
                continue;
            }

            if ((match = MimiCodebook().Match(name)).Success)
            {
                string stage = match.Groups[1].Value == "first" ? "semantic" : "acoustic";
                var usage = tensors[name[..^"embedding_sum".Length] + "cluster_usage"].ToWeightInfo();
                collector.Add(WeightInfo.Derived($"quantizer.{stage}.layers.{match.Groups[2].Value}.embed", DataType.F32, w.Shape, () => Codebook(w, usage)));
            }
            else if ((match = MimiProjection().Match(name)).Success)
            {
                string stage = match.Groups[1].Value == "first" ? "semantic" : "acoustic";
                collector.Add(HfTransforms.Plain(w, $"quantizer.{stage}.{match.Groups[2].Value}.weight"));
            }
            else if (name == "downsample.conv.conv.conv.weight")
            {
                collector.Add(HfTransforms.Plain(w, "downsample.weight"));
            }
            else if (name == "upsample.convtr.convtr.convtr.weight")
            {
                collector.Add(HfTransforms.Plain(w, "upsample.weight"));
            }
            else if ((match = MimiSeanet().Match(name)).Success)
            {
                string rest = match.Groups[2].Value.Replace(".convtr.convtr.", ".", StringComparison.Ordinal).Replace(".conv.conv.", ".", StringComparison.Ordinal);
                collector.Add(HfTransforms.Plain(w, $"{match.Groups[1].Value}.layers.{rest}"));
            }
            else if ((match = MimiTransformer().Match(name)).Success)
            {
                string p = $"{match.Groups[1].Value}_transformer.layers.{match.Groups[2].Value}.";
                string rest = match.Groups[3].Value;
                if (rest == "self_attn.in_proj_weight")
                {
                    long rows = w.Shape[0].Fixed / 3;
                    collector.Add(w.RowSlice(p + "self_attn.q_proj.weight", 0, rows));
                    collector.Add(w.RowSlice(p + "self_attn.k_proj.weight", rows, rows));
                    collector.Add(w.RowSlice(p + "self_attn.v_proj.weight", 2 * rows, rows));
                    continue;
                }

                string? target = rest switch
                {
                    "norm1.weight" => "input_layernorm.weight",
                    "norm1.bias" => "input_layernorm.bias",
                    "norm2.weight" => "post_attention_layernorm.weight",
                    "norm2.bias" => "post_attention_layernorm.bias",
                    "linear1.weight" => "mlp.fc1.weight",
                    "linear2.weight" => "mlp.fc2.weight",
                    "layer_scale_1.scale" => "self_attn_layer_scale.scale",
                    "layer_scale_2.scale" => "mlp_layer_scale.scale",
                    "self_attn.out_proj.weight" => "self_attn.o_proj.weight",
                    _ => null,
                };
                if (target is null)
                {
                    collector.AddUnmapped(name);
                }
                else
                {
                    collector.Add(HfTransforms.Plain(w, p + target));
                }
            }
            else
            {
                collector.AddUnmapped(name);
            }
        }

        collector.ThrowIfUnmapped("mimi");
    }

    // A codebook from its EMA statistics: embedding_sum / max(cluster_usage, 1e-5) (the package's EuclideanCodebook).
    private static byte[] Codebook(WeightInfo sum, WeightInfo usage)
    {
        var values = HfTransforms.DecodeF32(sum);
        var counts = HfTransforms.DecodeF32(usage);
        long width = sum.Shape[1].Fixed;
        for (int row = 0; row < counts.Length; row++)
        {
            float divisor = MathF.Max(counts[row], 1e-5f);
            for (long i = 0; i < width; i++)
            {
                values[(row * width) + i] /= divisor;
            }
        }

        return HfTransforms.EncodeF32(values);
    }

    // The text tokenizer: SentencePiece unigram pieces (with byte fallback); only decoding is used.
    private static void AddTokenizer(Dictionary<string, object> metadata, string path)
    {
        var spm = SentencePieceModelFile.Read(path);
        metadata[CanonicalKeys.TokenizerModel] = "unigram";
        metadata[CanonicalKeys.TokenizerTokens] = spm.Pieces;
        metadata[CanonicalKeys.TokenizerScores] = spm.Scores;
        metadata[CanonicalKeys.TokenizerTokenTypes] = spm.Types;
        metadata[CanonicalKeys.TokenizerAddSpacePrefix] = spm.AddDummyPrefix;
        int unknown = Array.IndexOf(spm.Types, 2);
        if (unknown >= 0)
        {
            metadata["tokenizer.unknown_token_id"] = unknown;
        }
    }

    [GeneratedRegex(@"^transformer\.layers\.(\d+)\.", RegexOptions.CultureInvariant)]
    private static partial Regex MainLayer();

    [GeneratedRegex(@"^transformer\.layers\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex MainTensor();

    [GeneratedRegex(@"^emb\.(\d+)\.weight$", RegexOptions.CultureInvariant)]
    private static partial Regex AudioEmbedding();

    [GeneratedRegex(@"^depformer\.layers\.(\d+)\.", RegexOptions.CultureInvariant)]
    private static partial Regex DepthLayer();

    [GeneratedRegex(@"^depformer\.layers\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex DepthTensor();

    [GeneratedRegex(@"^gating\.(\d+)\.linear_(in|out)\.weight$", RegexOptions.CultureInvariant)]
    private static partial Regex DepthGating();

    [GeneratedRegex(@"^depformer_emb\.(\d+)\.weight$", RegexOptions.CultureInvariant)]
    private static partial Regex DepthEmbedding();

    [GeneratedRegex(@"^depformer_in\.(\d+)\.weight$", RegexOptions.CultureInvariant)]
    private static partial Regex DepthInput();

    [GeneratedRegex(@"^linears\.(\d+)\.weight$", RegexOptions.CultureInvariant)]
    private static partial Regex DepthHead();

    [GeneratedRegex(@"^quantizer\.rvq_(first|rest)\.vq\.layers\.(\d+)\._codebook\.embedding_sum$", RegexOptions.CultureInvariant)]
    private static partial Regex MimiCodebook();

    [GeneratedRegex(@"^quantizer\.rvq_(first|rest)\.(input_proj|output_proj)\.weight$", RegexOptions.CultureInvariant)]
    private static partial Regex MimiProjection();

    [GeneratedRegex(@"^(encoder|decoder)\.model\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex MimiSeanet();

    [GeneratedRegex(@"^(encoder|decoder)_transformer\.transformer\.layers\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex MimiTransformer();
}
