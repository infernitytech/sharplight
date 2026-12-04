using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Importer for Kyutai's Pocket TTS as released (<c>kyutai/pocket-tts</c>, <c>kyutai/pocket-tts-without-voice-cloning</c>): a language folder (<c>languages/english</c>, ...) with
/// <c>model.safetensors</c> (the flow language model under <c>flow_lm.</c> and the Mimi codec under <c>mimi.</c>; no <c>config.json</c>), <c>tokenizer.json</c> and the predefined voices
/// in <c>embeddings/*.safetensors</c> (key-value caches of the transformer) → canonical <c>pockettts</c> (documented on <c>PocketTtsAdapter</c>). Opens the language folder, its
/// <c>model.safetensors</c>, or the repository folder (its <c>languages/english</c>). The hyper-parameters come from the tensor shapes and the reference package's per-language and per-variant settings (by the folder name, <c>PocketTtsLanguages</c>);
/// the Mimi encoder (<c>mimi.encoder.*</c>, <c>mimi.encoder_transformer.*</c>, <c>mimi.downsample.*</c>) and <c>flow_lm.speaker_proj_weight</c> are imported for voice cloning when the
/// encoder holds weights (<c>kyutai/pocket-tts</c> and its re-uploads; <c>kyutai/pocket-tts-without-voice-cloning</c> ships it zeroed, so it is left out there).
/// </summary>
public sealed partial class PocketTtsImporter : IModelImporter
{
    /// <summary>The format id.</summary>
    public const string FormatName = "pocket-tts";

    // The canonical architecture (the adapter's id and the metadata prefix), not the format id.
    private const string ArchitectureName = Architectures.PocketTtsParameters.Architecture;
    private const string WeightsFile = "model.safetensors";
    private const string Marker = "flow_lm.bos_emb";
    private const int SampleRate = 24000;
    private const int HeadDim = 64;
    private const int CodecWindow = 250;
    private const float RopeBase = 10000f;
    private const string SpeakerProjection = "flow_lm.speaker_proj_weight";
    private const string Downsample = "mimi.downsample.conv.conv.weight";

    /// <inheritdoc/>
    public string Format => FormatName;

    /// <inheritdoc/>
    public int Priority => 20;

    /// <inheritdoc/>
    /// <remarks>Recognizes what <see cref="CanOpen"/> accepts and reports its kind from the folder layout; nothing else is checked before the import.</remarks>
    public ModelInspection? Inspect(ModelInspectionSource source)
        => source.Path is { } path && CanOpen(path) ? new ModelInspection { Format = Format, Kind = ModelKinds.SpeechSynthesis, Support = SupportLevel.Supported } : null;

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
        catch (System.Text.Json.JsonException)
        {
            return false;
        }
    }

    /// <summary>Opens a Pocket TTS language folder.</summary>
    /// <param name="path">The language folder, its <c>model.safetensors</c>, or the repository folder.</param>
    /// <returns>The canonical source; it owns the memory-mapped files.</returns>
    /// <exception cref="NotSupportedException">The folder is not a Pocket TTS model of a supported layout.</exception>
    public ModelSource Open(string path)
    {
        string folder = Locate(path) ?? throw new NotSupportedException($"'{path}' is not a Pocket TTS model folder (model.safetensors with flow_lm.* tensors and tokenizer.json, no config.json).");
        var owned = new List<IDisposable>();
        try
        {
            var file = SafetensorsFile.Open(Path.Combine(folder, WeightsFile));
            owned.Add(file);
            var tensors = file.Tensors;
            var (weights, metadata) = Map(tensors);
            string language = Path.GetFileName(folder.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
            string a = ArchitectureName + ".";
            Architectures.PocketTtsLanguages.AddTo(metadata, language);
            metadata[CanonicalKeys.Architecture] = ArchitectureName;
            metadata[CanonicalKeys.Name] = "pocket-tts-" + language;
            HfTokenizerTranslator.AddTo(metadata, folder, HfConfig.Parse("{}", folder));
            var attachments = new Dictionary<string, IWeightSource>(StringComparer.Ordinal);
            AddVoices(Path.Combine(folder, "embeddings"), (int)metadata[a + "layer_count"], attachments, owned);
            return new ModelSource
            {
                Format = FormatName,
                Architecture = ArchitectureName,
                Metadata = metadata,
                Weights = weights,
                Attachments = attachments,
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

    // The language folder a path names, or null when it is not a Pocket TTS model.
    private static string? Locate(string path)
    {
        string? folder = File.Exists(path) && Path.GetFileName(path) == WeightsFile ? Path.GetDirectoryName(Path.GetFullPath(path))
            : Directory.Exists(path) ? path : null;
        if (folder is null)
        {
            return null;
        }

        if (!File.Exists(Path.Combine(folder, WeightsFile)) && Directory.Exists(Path.Combine(folder, "languages", "english")))
        {
            folder = Path.Combine(folder, "languages", "english");
        }

        if (!File.Exists(Path.Combine(folder, WeightsFile)) || !File.Exists(Path.Combine(folder, "tokenizer.json")) || File.Exists(Path.Combine(folder, "config.json")))
        {
            return null;
        }

        using var file = SafetensorsFile.Open(Path.Combine(folder, WeightsFile));
        return file.Tensors.ContainsKey(Marker) ? folder : null;
    }

    private static (Dictionary<string, WeightInfo> Weights, Dictionary<string, object> Metadata) Map(IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        if (tensors.ContainsKey("flow_lm.z_proj.weight") || tensors.ContainsKey("flow_lm.conditioner.proj.weight"))
        {
            throw new NotSupportedException("Pocket TTS variants with a latent projection (z_dim) or a low-rank text table are not supported.");
        }

        long Dim(string name, int axis) => tensors.TryGetValue(name, out var t) ? t.Shape[axis] : throw new NotSupportedException($"Pocket TTS: the tensor '{name}' is missing.");
        int Count(Regex pattern) => tensors.Keys.Select(k => pattern.Match(k)).Where(m => m.Success).Select(m => m.Groups[1].Value).Distinct().Count();

        int hidden = (int)Dim("flow_lm.conditioner.embed.weight", 1);
        int timeConditions = Count(TimeEmbed());
        if (timeConditions != 2)
        {
            throw new NotSupportedException($"Pocket TTS: only Lagrangian self-distillation heads (two time conditions) are supported, this one has {timeConditions}.");
        }

        string a = ArchitectureName + ".";
        string c = a + "codec.";
        var ratios = Enumerable.Range(0, 64).Where(n => tensors.ContainsKey($"mimi.decoder.model.{n}.convtr.weight"))
            .Select(n => tensors[$"mimi.decoder.model.{n}.convtr.weight"].Shape[2] / 2).ToList();
        int stages = ratios.Count;
        int lastConv = Enumerable.Range(0, 64).Last(n => tensors.ContainsKey($"mimi.decoder.model.{n}.conv.weight"));
        int residualBlocks = Count(DecoderBlock());
        int codecHidden = (int)Dim("mimi.decoder.model.0.conv.weight", 1);
        long stride = Dim("mimi.upsample.convtr.convtr.weight", 2) / 2;
        double frameRate = SampleRate / (double)(ratios.Aggregate(1L, (x, y) => x * y) * stride);
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "layer_count"] = Count(LmLayer()),
            [a + "hidden_size"] = hidden,
            [a + "attention.head_count"] = hidden / HeadDim,
            [a + "intermediate_size"] = (int)Dim("flow_lm.transformer.layers.0.linear1.weight", 0),
            [a + "rope.base"] = RopeBase,
            [a + "latent_dim"] = (int)Dim(Marker, 0),
            [a + "flow.dim"] = (int)Dim("flow_lm.flow_net.input_proj.weight", 0),
            [a + "flow.depth"] = Count(FlowBlock()),
            [a + "flow.time_conditions"] = timeConditions,
            [a + "text_rows"] = (int)Dim("flow_lm.conditioner.embed.weight", 0),
            [a + "insert_bos_before_voice"] = tensors.ContainsKey("flow_lm.bos_before_voice"),
            [a + "decode_steps"] = 1,
            [a + "max_chunk_tokens"] = 50,
            [c + "sample_rate"] = SampleRate,
            [c + "frame_rate"] = (float)frameRate,
            [c + "hidden_size"] = codecHidden,
            [c + "num_filters"] = (int)Dim($"mimi.decoder.model.{lastConv}.conv.weight", 1),
            [c + "kernel_size"] = (int)Dim("mimi.decoder.model.0.conv.weight", 2),
            [c + "last_kernel_size"] = (int)Dim($"mimi.decoder.model.{lastConv}.conv.weight", 2),
            [c + "residual_kernel_size"] = (int)Dim("mimi.decoder.model.3.block.1.conv.weight", 2),
            [c + "dilation_growth_rate"] = 2,
            [c + "residual_layers"] = stages == 0 ? 0 : residualBlocks / stages,
            [c + "compress"] = (int)(Dim("mimi.decoder.model.3.block.1.conv.weight", 1) / Dim("mimi.decoder.model.3.block.1.conv.weight", 0)),
            [c + "upsampling_ratios"] = ratios.ToArray(),
            [c + "transformer.layers"] = Count(CodecLayer()),
            [c + "transformer.heads"] = codecHidden / HeadDim,
            [c + "transformer.head_dim"] = HeadDim,
            [c + "transformer.norm_eps"] = 1e-5f,
            [c + "transformer.sliding_window"] = CodecWindow,
            [c + "transformer.activation"] = "gelu_tanh",
            [c + "transformer.rope_base"] = RopeBase,
            [c + "transformer.rope_style"] = "normal",
        };

        bool cloning = HasEncoder(tensors);
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        foreach (var (name, tensor) in tensors)
        {
            if (name.StartsWith("flow_lm.", StringComparison.Ordinal))
            {
                if (name != SpeakerProjection || cloning)
                {
                    Add(weights, WeightTransforms.Plain(tensor.ToWeightInfo(), name));
                }

                continue;
            }

            if (CodecName(name, cloning) is { } target)
            {
                var info = tensor.ToWeightInfo();
                if (target.EndsWith(".self_attn.in_proj.weight", StringComparison.Ordinal))
                {
                    string stem = target[..^"in_proj.weight".Length];
                    long rows = info.Shape[0].Fixed / 3;
                    Add(weights, WeightValues.ToF32(info.RowSlice(stem + "q_proj.weight", 0, rows), stem + "q_proj.weight"));
                    Add(weights, WeightValues.ToF32(info.RowSlice(stem + "k_proj.weight", rows, rows), stem + "k_proj.weight"));
                    Add(weights, WeightValues.ToF32(info.RowSlice(stem + "v_proj.weight", 2 * rows, rows), stem + "v_proj.weight"));
                }
                else
                {
                    Add(weights, WeightValues.ToF32(info, target));
                }
            }
        }

        return (weights, md);
    }

    private static void Add(Dictionary<string, WeightInfo> weights, WeightInfo info) => weights[info.Name] = info;

    // Whether the checkpoint can clone voices: the speaker projection and the Mimi encoder are there and hold weights (the release without voice cloning zeroes the encoder).
    private static unsafe bool HasEncoder(IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        if (!tensors.ContainsKey(SpeakerProjection) || !tensors.ContainsKey(Downsample))
        {
            return false;
        }

        foreach (string name in (string[])["mimi.encoder.model.0.conv.weight", "mimi.encoder_transformer.transformer.layers.0.self_attn.in_proj.weight"])
        {
            if (!tensors.TryGetValue(name, out var tensor) || new ReadOnlySpan<byte>(tensor.Pointer, checked((int)tensor.ByteLength)).IndexOfAnyExcept((byte)0) < 0)
            {
                return false;
            }
        }

        return true;
    }

    // The canonical codec name of a Mimi tensor (codec. + MimiAdapter's names), or null for one that is not imported (the encoder's when the checkpoint cannot clone voices).
    private static string? CodecName(string name, bool encoder)
    {
        const string p = "codec.";
        if (encoder)
        {
            if (name == Downsample)
            {
                return p + "downsample.weight";
            }

            if (name.StartsWith("mimi.encoder.model.", StringComparison.Ordinal))
            {
                return p + "encoder.layers." + name["mimi.encoder.model.".Length..].Replace(".conv.", ".", StringComparison.Ordinal);
            }

            if (EncoderLayerTensor().Match(name) is { Success: true } e)
            {
                return $"{p}encoder_transformer.layers.{e.Groups[1].Value}.{TransformerName(e.Groups[2].Value)}";
            }
        }

        if (name == "mimi.quantizer.output_proj.weight")
        {
            return p + "quantizer.output_proj.weight";
        }

        if (name == "mimi.upsample.convtr.convtr.weight")
        {
            return p + "upsample.weight";
        }

        if (name.StartsWith("mimi.decoder.model.", StringComparison.Ordinal))
        {
            return p + "decoder.layers." + name["mimi.decoder.model.".Length..].Replace(".convtr.", ".", StringComparison.Ordinal).Replace(".conv.", ".", StringComparison.Ordinal);
        }

        if (CodecLayerTensor().Match(name) is { Success: true } m)
        {
            return $"{p}decoder_transformer.layers.{m.Groups[1].Value}.{TransformerName(m.Groups[2].Value)}";
        }

        return null;
    }

    // The canonical name of a Mimi transformer layer's tensor (the part after transformer.layers.{i}.).
    private static string TransformerName(string name)
        => name switch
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
            "self_attn.in_proj.weight" => "self_attn.in_proj.weight",
            var other => throw new NotSupportedException($"Pocket TTS: unexpected Mimi transformer tensor '{other}'."),
        };

    private static void AddVoices(string folder, int layers, Dictionary<string, IWeightSource> attachments, List<IDisposable> owned)
    {
        if (!Directory.Exists(folder))
        {
            return;
        }

        foreach (string path in Directory.EnumerateFiles(folder, "*.safetensors").Order(StringComparer.Ordinal))
        {
            var file = SafetensorsFile.Open(path);
            owned.Add(file);
            string name = Path.GetFileNameWithoutExtension(path);
            for (int il = 0; il < layers; il++)
            {
                if (!file.Tensors.TryGetValue($"transformer.layers.{il}.self_attn/cache", out var cache) || cache.Shape.Length != 5 || cache.Shape[0] != 2 || cache.Shape[1] != 1)
                {
                    throw new InvalidDataException($"{path}: a Pocket TTS voice holds a [2, 1, rows, heads, head width] cache per layer (layer {il} is missing or has another shape).");
                }

                var info = cache.ToWeightInfo();
                if (info.Type != DataType.F32)
                {
                    info = WeightValues.ToF32(info, info.Name);
                }

                attachments[$"voices/{name}/{il.ToString(CultureInfo.InvariantCulture)}.f32"] = info.Source;
            }
        }
    }

    [GeneratedRegex(@"^flow_lm\.transformer\.layers\.(\d+)\.", RegexOptions.CultureInvariant)]
    private static partial Regex LmLayer();

    [GeneratedRegex(@"^flow_lm\.flow_net\.res_blocks\.(\d+)\.", RegexOptions.CultureInvariant)]
    private static partial Regex FlowBlock();

    [GeneratedRegex(@"^flow_lm\.flow_net\.time_embed\.(\d+)\.", RegexOptions.CultureInvariant)]
    private static partial Regex TimeEmbed();

    [GeneratedRegex(@"^mimi\.decoder_transformer\.transformer\.layers\.(\d+)\.", RegexOptions.CultureInvariant)]
    private static partial Regex CodecLayer();

    [GeneratedRegex(@"^mimi\.decoder_transformer\.transformer\.layers\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex CodecLayerTensor();

    [GeneratedRegex(@"^mimi\.encoder_transformer\.transformer\.layers\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex EncoderLayerTensor();

    [GeneratedRegex(@"^mimi\.decoder\.model\.(\d+)\.block\.1\.conv\.weight$", RegexOptions.CultureInvariant)]
    private static partial Regex DecoderBlock();
}
