using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Importer for Kyutai's Moshi as released for the <c>moshi</c> PyTorch package (<c>kyutai/moshiko-pytorch-bf16</c>, <c>kyutai/moshika-pytorch-bf16</c>): a folder with
/// <c>model.safetensors</c> (the LM: a 7B temporal transformer over the sum of a text and 16 audio-codebook embeddings, and the depformer that predicts Moshi's 8 codebooks of a frame;
/// no <c>config.json</c>), the Mimi codec <c>tokenizer-*.safetensors</c> and the text tokenizer <c>tokenizer_spm_32k_3.model</c> → canonical <c>moshi</c> (documented on
/// <c>MoshiAdapter</c>). Opens the folder or its <c>model.safetensors</c>. The hyper-parameters are those of the package's <c>loaders._lm_kwargs</c> checked against the tensor shapes.
/// </summary>
/// <remarks>
/// The temporal transformer maps to the canonical decoder: the fused <c>in_proj_weight</c> splits into q, k and v (q and k rows reordered from Kyutai's interleaved rotary pairs to
/// rotate-half order per head), the gated MLP's <c>linear_in</c> into gate (first half) and up, the RMS norms' <c>alpha</c> become norm weights, <c>text_linear</c> is the output head
/// (and stands in for the token embedding: inputs are host-composed embedding rows). The depformer keeps its step-wise weights under <c>depth.{step}.</c>, its shared norms under
/// <c>depth.</c>. The quantized checkpoints (<c>model.q8.safetensors</c>) and the delayed-streams models built on the same code (Kyutai STT / TTS, Hibiki) are not covered.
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
    /// <param name="path">The folder or its <c>model.safetensors</c>.</param>
    /// <returns>The canonical source; it owns the memory-mapped files.</returns>
    /// <exception cref="NotSupportedException">The folder is not a Moshi model of a supported layout.</exception>
    public ModelSource Open(string path)
    {
        var (folder, codecFile) = Locate(path) ?? throw new NotSupportedException(
            $"'{path}' is not a Moshi model folder (model.safetensors with depformer_* tensors, a Mimi tokenizer-*.safetensors and {TextTokenizerFile}, no config.json).");
        var owned = new List<IDisposable>();
        try
        {
            var lm = SafetensorsFile.Open(Path.Combine(folder, WeightsFile));
            owned.Add(lm);
            var codec = SafetensorsFile.Open(codecFile);
            owned.Add(codec);
            var metadata = HyperParameters(lm.Tensors);
            var collector = new HfWeightCollector();
            MapLm(collector, lm.Tensors, (int)metadata[FormatName + ".depformer.steps"]);
            var codecCollector = new HfWeightCollector();
            MapMimi(codecCollector, codec.Tensors);
            foreach (var (name, w) in codecCollector.Weights)
            {
                collector.Add(w.As("codec." + name));
            }

            AddTokenizer(metadata, Path.Combine(folder, TextTokenizerFile));
            metadata[CanonicalKeys.Architecture] = FormatName;
            metadata[CanonicalKeys.Name] = Path.GetFileName(folder.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
            return new ModelSource
            {
                Format = FormatName,
                Architecture = FormatName,
                Metadata = metadata,
                Weights = new Dictionary<string, WeightInfo>(collector.Weights, StringComparer.Ordinal),
                OwnedResources = owned,
                Path = folder,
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

    // The folder and its Mimi file, or null when the path is not a Moshi model.
    private static (string Folder, string Codec)? Locate(string path)
    {
        string? folder = File.Exists(path) && Path.GetFileName(path) == WeightsFile ? Path.GetDirectoryName(Path.GetFullPath(path))
            : Directory.Exists(path) ? path : null;
        if (folder is null || !File.Exists(Path.Combine(folder, WeightsFile)) || !File.Exists(Path.Combine(folder, TextTokenizerFile))
            || File.Exists(Path.Combine(folder, "config.json")))
        {
            return null;
        }

        string? codec = Directory.EnumerateFiles(folder, "tokenizer-*.safetensors").Order(StringComparer.Ordinal).FirstOrDefault();
        if (codec is null)
        {
            return null;
        }

        using var file = SafetensorsFile.Open(Path.Combine(folder, WeightsFile));
        return file.Tensors.ContainsKey(Marker) ? (folder, codec) : null;
    }

    private static Dictionary<string, object> HyperParameters(IReadOnlyDictionary<string, SafetensorsTensor> t)
    {
        long Dim(string name, int axis) => t.TryGetValue(name, out var x) ? x.Shape[axis] : throw new NotSupportedException($"Moshi: the tensor '{name}' is missing.");
        int Count(Regex pattern) => t.Keys.Select(k => pattern.Match(k)).Where(m => m.Success).Select(m => m.Groups[1].Value).Distinct().Count();

        int hidden = (int)Dim("text_emb.weight", 1);
        int textCard = (int)Dim("text_linear.weight", 0);
        int card = (int)Dim("linears.0.weight", 0);
        int audioStreams = Count(AudioEmbedding());
        int depSteps = Count(DepthHead());
        int depHidden = (int)Dim("depformer_text_emb.weight", 1);
        int depLayers = Count(DepthLayer());
        int ffn = (int)Dim("transformer.layers.0.gating.linear_out.weight", 1);
        int depFfn = (int)Dim("depformer.layers.0.gating.0.linear_out.weight", 1);
        if (t.ContainsKey("transformer.layers.0.cross_attention.in_proj_weight") || t.Keys.Any(k => k.StartsWith("condition_provider.", StringComparison.Ordinal))
            || t.ContainsKey("depformer.layers.0.self_attn.in_proj.lora_A.weight"))
        {
            throw new NotSupportedException("Moshi: conditioned or cross-attending variants (Kyutai TTS, Hibiki) are not supported.");
        }

        if (Dim("text_emb.weight", 0) != textCard + 1 || depSteps != audioStreams / 2 || Dim("depformer.layers.0.self_attn.in_proj_weight", 0) != 3L * depHidden * depSteps)
        {
            throw new NotSupportedException("Moshi: only the Moshi layout (text + Moshi's and the user's codebooks, one depformer weight set per step) is supported.");
        }

        // The delays of the package's _lm_kwargs: text and both semantic codebooks 0, the acoustic codebooks 1.
        int dep = depSteps;
        var delays = new int[1 + audioStreams];
        for (int s = 0; s < audioStreams; s++)
        {
            delays[1 + s] = s % dep == 0 ? 0 : 1;
        }

        string d = "decoder.";
        string a = FormatName + ".";
        string m = a + "codec.";
        var ratios = new long[] { 8, 6, 5, 4 };

        return new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [d + "layer_count"] = Count(MainLayer()),
            [d + "hidden_size"] = hidden,
            [d + "ffn_hidden_size"] = ffn,
            [d + "norm_eps"] = NormEps,
            [d + "attention.head_count"] = hidden / HeadDim,
            [d + "attention.kv_head_count"] = hidden / HeadDim,
            [d + "attention.head_dim"] = HeadDim,
            [d + "rope.dim"] = HeadDim,
            [d + "rope.base"] = RopeBase,
            [d + "rope.style"] = "neox",
            [d + "mlp.activation"] = "silu",
            [d + "context_length"] = Context,
            [a + "text_card"] = textCard,
            [a + "card"] = card,
            [a + "audio_streams"] = audioStreams,
            [a + "delays"] = delays,
            [a + "text_padding_id"] = 3,
            [a + "end_of_text_padding_id"] = 0,
            [a + "depformer.steps"] = depSteps,
            [a + "depformer.hidden_size"] = depHidden,
            [a + "depformer.layer_count"] = depLayers,
            [a + "depformer.head_count"] = depHidden / DepthHeadDim,
            [a + "depformer.ffn_hidden_size"] = depFfn,
            [a + "depformer.norm_eps"] = NormEps,
            [a + "sampling.temperature"] = 0.8f,
            [a + "sampling.top_k"] = 250f,
            [a + "sampling.text_temperature"] = 0.7f,
            [a + "sampling.text_top_k"] = 25f,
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
            [m + "default_codebooks"] = dep,
            [m + "transformer.layers"] = 8,
            [m + "transformer.heads"] = 8,
            [m + "transformer.head_dim"] = 64,
            [m + "transformer.norm_eps"] = 1e-5f,
            [m + "transformer.sliding_window"] = 250,
            [m + "transformer.activation"] = "gelu",
            [m + "transformer.rope_base"] = RopeBase,
            [m + "transformer.rope_style"] = "normal",
        };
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
