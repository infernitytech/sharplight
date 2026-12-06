using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Imaging;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tokenizers;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face OneFormer (<c>oneformer</c>: OneFormerForUniversalSegmentation on a Swin backbone, e.g. <c>shi-labs/oneformer_ade20k_swin_tiny</c>, #970, or on
/// DiNAT, <c>shi-labs/oneformer_{ade20k,coco,cityscapes}_dinat_large</c>, #971) →
/// canonical <c>oneformer</c> (documented on <c>Mask2FormerAdapter</c>, which builds both). The Swin backbone and the pixel decoder have Mask2Former's layout
/// and names (<see cref="Mask2FormerHfMapping"/>); the transformer module adds the task MLP and the query transformer. The task token's input is the CLIP token
/// ids of "the task is {semantic|instance|panoptic}" (the processor's <c>task_inputs</c>: padded to <c>task_seq_len</c> with 0); they are computed here with the
/// checkpoint's CLIP tokenizer (<c>vocab.json</c> + <c>merges.txt</c>) and stored as <c>oneformer.task.inputs.*</c>. The text mapper (training only, absent
/// from the released checkpoints) and the loss weights are not read. The processor's shortest-edge resize (512 px for ADE20K) becomes a fixed square of that
/// side for the built graphs; its shortest / longest edge are kept as <c>resize.*</c>, with which the client runs Swin models at transformers' aspect-preserving
/// size on graphs rebuilt per input size (#1863). Not supported: other backbones, Swin absolute position embeddings, pre-norm layers,
/// input projections in the transformer module.
/// </summary>
internal sealed partial class OneFormerHfMapping : IHfArchitectureMapping
{
    /// <inheritdoc/>
    public string Architecture => "oneformer";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["oneformer"];

    /// <inheritdoc/>
    public bool NeedsTokenizer => false;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig c)
    {
        if (c.Get("backbone_config") is not { ValueKind: JsonValueKind.Object } backbone
            || !backbone.TryGetProperty("model_type", out var type) || type.GetString() is not ("swin" or "dinat"))
        {
            yield return "oneformer: only Swin and DiNAT backbones are supported.";
            yield break;
        }

        if (type.GetString() == "dinat")
        {
            foreach (string problem in Mask2FormerHfMapping.ValidateDinat(backbone, "oneformer"))
            {
                yield return problem;
            }
        }

        if (backbone.TryGetProperty("use_absolute_embeddings", out var absolute) && absolute.ValueKind == JsonValueKind.True)
        {
            yield return "oneformer: Swin absolute position embeddings are not supported.";
        }

        if (c.GetBool("pre_norm") == true)
        {
            yield return "oneformer: pre-norm decoder layers are not supported.";
        }

        if (c.GetBool("enforce_input_proj") == true || (c.GetInt("hidden_dim") ?? 256) != (c.GetInt("conv_dim") ?? 256))
        {
            yield return "oneformer: input projections in the transformer module (hidden_dim != conv_dim) are not supported.";
        }

        if ((c.GetInt("common_stride") ?? 4) != 4 || Ints(c, "strides") is { } strides && !strides.SequenceEqual([4, 8, 16, 32]))
        {
            yield return "oneformer: only feature strides 4, 8, 16, 32 with a common stride of 4 are supported.";
        }

        if (!File.Exists(Path.Combine(c.Directory, "vocab.json")) || !File.Exists(Path.Combine(c.Directory, "merges.txt")))
        {
            yield return "oneformer: the checkpoint's CLIP tokenizer (vocab.json + merges.txt) is needed for the task token.";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        var processor = HfImageProcessorConfig.Read(c.Directory, 512);
        int shortestEdge = 0;
        int longestEdge = 0;
        if (processor.ResizeMode is ImageResizeMode.ShortestEdge or ImageResizeMode.LongestEdge)
        {
            int side = processor.ResizeMode == ImageResizeMode.ShortestEdge ? processor.ShortestEdge : processor.LongestEdge;
            if (processor.ResizeMode == ImageResizeMode.ShortestEdge)
            {
                // The aspect-preserving resize the client runs on rebuilt graphs (#1863): shortest edge, longest edge cap.
                shortestEdge = processor.ShortestEdge;
                string file = Path.Combine(c.Directory, "preprocessor_config.json");
                longestEdge = File.Exists(file) && JsonValues.ReadFile(file).Property("size") is { ValueKind: JsonValueKind.Object } size ? size.Int("longest_edge", 0) : 0;
            }

            processor = processor with { ResizeMode = ImageResizeMode.Exact, Width = side, Height = side };
        }

        var backbone = c.Get("backbone_config")!.Value;
        string List(JsonElement e, string key) => string.Join(',', e.GetProperty(key).EnumerateArray().Select(v => v.GetInt32()));
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "image_size"] = HfImageProcessorConfig.InputSize(processor, 512),
            [a + "hidden_size"] = c.GetInt("hidden_dim") ?? 256,
            [a + "mask_feature_size"] = c.GetInt("mask_dim") ?? 256,
            [a + "head_count"] = c.GetInt("num_attention_heads") ?? 8,
            [a + "pixel.layer_count"] = c.GetInt("encoder_layers") ?? 6,
            [a + "pixel.ffn_hidden_size"] = c.GetInt("encoder_feedforward_dim") ?? 1024,
            [a + "pixel.point_count"] = 4,
            [a + "decoder.layer_count"] = (c.GetInt("decoder_layers") ?? 10) - 1,
            [a + "decoder.ffn_hidden_size"] = c.GetInt("dim_feedforward") ?? 2048,
            [a + "query_count"] = c.GetInt("num_queries") ?? 150,
            [a + "query.layer_count"] = c.GetInt("query_dec_layers") ?? 2,
            [a + "task_norm"] = c.GetBool("use_task_norm") ?? true,
            [CanonicalKeys.ImageProcessor] = processor.ToJson().ToJsonString(),
        };
        if (shortestEdge > 0)
        {
            md[a + "resize.shortest_edge"] = shortestEdge;
            md[a + "resize.longest_edge"] = longestEdge;
        }

        if (Mask2FormerHfMapping.IsDinat(c))
        {
            md[a + "backbone.type"] = "dinat";
            DinatHfMapping.BackboneHyperParameters(backbone, a + "backbone.", "norm_eps", md);
        }
        else
        {
            md[a + "backbone.embed_dim"] = backbone.GetProperty("embed_dim").GetInt32();
            md[a + "backbone.depths"] = List(backbone, "depths");
            md[a + "backbone.head_counts"] = List(backbone, "num_heads");
            md[a + "backbone.window"] = backbone.GetProperty("window_size").GetInt32();
            md[a + "backbone.norm_eps"] = backbone.TryGetProperty("layer_norm_eps", out var eps) ? eps.GetSingle() : 1e-5f;
        }

        var tokenizer = ClipTokenizer(c.Directory);
        int length = c.GetInt("task_seq_len") ?? 77;
        foreach (string task in new[] { "semantic", "instance", "panoptic" })
        {
            md[a + "task.inputs." + task] = string.Join(',', TaskInputs(tokenizer, task, length));
        }

        if (c.Get("id2label") is { ValueKind: JsonValueKind.Object } map)
        {
            md[CanonicalKeys.ClassifierLabels] = map.EnumerateObject()
                .Select(p => (Index: int.Parse(p.Name, CultureInfo.InvariantCulture), Label: (p.Value.GetString() ?? "").Trim()))
                .OrderBy(p => p.Index).Select(p => p.Label).ToArray();
        }

        return md;
    }

    /// <summary>
    /// The processor's <c>task_inputs</c> for a task: the ids of "the task is {task}" with the start and end tokens, truncated to <paramref name="length"/>
    /// (ending with the end token, as transformers' truncation does) and padded with 0 (input ids times the attention mask).
    /// </summary>
    internal static int[] TaskInputs(ITokenizer tokenizer, string task, int length)
    {
        var ids = tokenizer.Encode($"the task is {task}", addSpecial: true);
        var result = new int[length];
        ids.AsSpan(0, Math.Min(ids.Length, length)).CopyTo(result);
        if (ids.Length > length && tokenizer.EosId is int eos)
        {
            result[length - 1] = eos;
        }

        return result;
    }

    /// <summary>The CLIP BPE tokenizer of a checkpoint folder (<c>vocab.json</c> + <c>merges.txt</c>).</summary>
    internal static ITokenizer ClipTokenizer(string directory)
    {
        using var vocab = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "vocab.json")));
        var entries = vocab.RootElement.EnumerateObject().Select(p => (Token: p.Name, Id: p.Value.GetInt32())).ToArray();
        var tokens = new string[entries.Max(e => e.Id) + 1];
        Array.Fill(tokens, "");
        foreach (var (token, id) in entries)
        {
            tokens[id] = token;
        }

        var merges = File.ReadLines(Path.Combine(directory, "merges.txt")).Where(l => l.Length > 0 && !l.StartsWith("#version", StringComparison.Ordinal)).ToArray();
        return TokenizerFactory.Create(new TokenizerData { Model = "clip", Tokens = tokens, Merges = merges });
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        const string Swin = "model.pixel_level_module.encoder.";
        const string Pixel = "model.pixel_level_module.decoder.";
        var collector = new HfWeightCollector();
        bool dinat = Mask2FormerHfMapping.IsDinat(c);
        foreach (var (rawName, tensor) in tensors)
        {
            if (rawName.EndsWith(".relative_position_index", StringComparison.Ordinal) || rawName.StartsWith("criterion.", StringComparison.Ordinal)
                || rawName.StartsWith("model.text_mapper.", StringComparison.Ordinal))
            {
                continue;
            }

            var info = tensor.ToWeightInfo();
            if (InProjName().Match(rawName) is { Success: true } inProj)
            {
                string p = inProj.Groups[1].Value == "query_transformer.decoder."
                    ? $"query.layers.{inProj.Groups[2].Value}.{(inProj.Groups[3].Value == "self_attn" ? "self_attn" : "cross_attn")}."
                    : $"decoder.layers.{inProj.Groups[2].Value}.cross_attn.";
                long d = info.Shape[0].Fixed / 3;
                bool bias = inProj.Groups[4].Value == "bias";
                string[] parts = ["q", "k", "v"];
                for (int i = 0; i < 3; i++)
                {
                    string name = p + parts[i] + (bias ? ".bias" : ".weight");
                    var slice = info.RowSlice(name, i * d, d);
                    collector.Add(bias ? WeightTransforms.Plain(slice, name) : slice);
                }

                continue;
            }

            string? canonical = rawName.StartsWith(Swin, StringComparison.Ordinal) ? Mask2FormerHfMapping.BackboneName(rawName[Swin.Length..], dinat)
                : rawName.StartsWith(Pixel, StringComparison.Ordinal) ? Mask2FormerHfMapping.PixelName(rawName[Pixel.Length..])
                : Rename(rawName);
            if (canonical is null)
            {
                collector.AddUnmapped(rawName);
                continue;
            }

            collector.Add(info.Shape.Rank == 1 ? WeightTransforms.Plain(info, canonical) : info.As(canonical));
        }

        collector.ThrowIfUnmapped(c.ModelType);
        return collector.Weights;
    }

    private static int[]? Ints(HfConfig c, string key)
        => c.Get(key) is { ValueKind: JsonValueKind.Array } v ? [.. v.EnumerateArray().Select(x => x.GetInt32())] : null;

    // The transformer module and the task encoder.
    private static string? Rename(string name)
    {
        const string Module = "model.transformer_module.";
        if (TaskMlpName().Match(name) is { Success: true } task)
        {
            return $"task.mlp.{task.Groups[1].Value}.{task.Groups[2].Value}";
        }

        if (!name.StartsWith(Module, StringComparison.Ordinal))
        {
            return null;
        }

        name = name[Module.Length..];
        string Suffix() => name[(name.LastIndexOf('.') + 1)..];
        switch (name)
        {
            case "queries_embedder.weight":
                return "decoder.query_embed";
            case "level_embed.weight":
                return "decoder.level_embed";
            case "decoder.decoder_norm.weight" or "decoder.decoder_norm.bias":
                return "decoder.norm." + Suffix();
            case "decoder.class_embed.weight" or "decoder.class_embed.bias":
                return "class_head." + Suffix();
            case "decoder.query_input_projection.weight" or "decoder.query_input_projection.bias":
                return "query.input_proj." + Suffix();
            case "decoder.query_transformer.decoder.norm.weight" or "decoder.query_transformer.decoder.norm.bias":
                return "query.norm." + Suffix();
        }

        if (MaskEmbedName().Match(name) is { Success: true } embed)
        {
            return $"decoder.mask_embed.{embed.Groups[1].Value}.{embed.Groups[2].Value}";
        }

        if (QueryLayerName().Match(name) is { Success: true } query)
        {
            string module = query.Groups[2].Value switch
            {
                "self_attn.out_proj" => "self_attn.o",
                "multihead_attn.out_proj" => "cross_attn.o",
                "norm1" => "self_norm",
                "norm2" => "cross_norm",
                "norm3" => "ffn_norm",
                "linear1" => "fc1",
                "linear2" => "fc2",
                _ => "",
            };
            return module.Length == 0 ? null : $"query.layers.{query.Groups[1].Value}.{module}.{query.Groups[3].Value}";
        }

        if (DecoderLayerName().Match(name) is not { Success: true } layer)
        {
            return null;
        }

        string target = layer.Groups[2].Value switch
        {
            "cross_attn.multihead_attn.out_proj" => "cross_attn.o",
            "cross_attn.norm" => "cross_norm",
            "self_attn.self_attn.q_proj" => "self_attn.q",
            "self_attn.self_attn.k_proj" => "self_attn.k",
            "self_attn.self_attn.v_proj" => "self_attn.v",
            "self_attn.self_attn.out_proj" => "self_attn.o",
            "self_attn.norm" => "self_norm",
            "ffn.linear1" => "fc1",
            "ffn.linear2" => "fc2",
            "ffn.norm" => "ffn_norm",
            _ => "",
        };
        return target.Length == 0 ? null : $"decoder.layers.{layer.Groups[1].Value}.{target}.{layer.Groups[3].Value}";
    }

    [GeneratedRegex(@"^model\.transformer_module\.decoder\.(query_transformer\.decoder\.)?layers\.(\d+)\.(self_attn|multihead_attn|cross_attn\.multihead_attn)\.in_proj_(weight|bias)$")]
    private static partial Regex InProjName();

    [GeneratedRegex(@"^model\.task_encoder\.task_mlp\.layers\.(\d+)\.0\.(weight|bias)$")]
    private static partial Regex TaskMlpName();

    [GeneratedRegex(@"^decoder\.mask_embed\.layers\.(\d+)\.0\.(weight|bias)$")]
    private static partial Regex MaskEmbedName();

    [GeneratedRegex(@"^decoder\.query_transformer\.decoder\.layers\.(\d+)\.(.+)\.(weight|bias)$")]
    private static partial Regex QueryLayerName();

    [GeneratedRegex(@"^decoder\.layers\.(\d+)\.(.+)\.(weight|bias)$")]
    private static partial Regex DecoderLayerName();
}
