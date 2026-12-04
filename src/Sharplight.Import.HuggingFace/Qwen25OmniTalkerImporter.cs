using System.Text.Json;
using Sharplight.Import.PyTorch;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Opens the talker of a Qwen2.5-Omni release folder (<c>Qwen/Qwen2.5-Omni-3B</c>, <c>-7B</c>; #1028) as a model of architecture
/// <c>qwen25_omni_talker</c>: transformers' <c>Qwen2_5OmniTalkerForConditionalGeneration</c>, a Qwen2 decoder with sectioned M-RoPE fed with embedding
/// rows that turns the thinker's hidden states into codec codes for token2wav. The folder itself opens as the thinker chat model
/// (<see cref="Qwen25OmniHfMapping"/>) and its <c>spk_dict.pt</c> as token2wav (<see cref="Qwen25OmniToken2WavImporter"/>), so this importer takes the
/// path <c>&lt;folder&gt;/talker</c>, which need not exist.
/// </summary>
/// <remarks>
/// Weights: the decoder (<c>talker.model.*</c>, <c>talker.codec_head</c> as the head) through the Qwen2 / M-RoPE mapping of the talker config, with a
/// one-row zero <c>token_embedding.weight</c> (every input row is an embedding row); host-side (prefix <c>qwen25_omni_talker.</c>):
/// <c>codec_embedding.weight</c> (<c>talker.model.embed_tokens</c>, [vocab, embedding_size], the thinker's width), <c>projection.{weight,bias}</c>
/// (<c>thinker_to_talker_proj</c>, applied to every input row) and <c>text_rows.weight</c>, the thinker's input embedding rows of the voices' text bos tokens,
/// text eos and text pad (f32, in the order of the <c>text_rows</c> key). Keys: the codec and text ids, the voices (<c>spk_dict.pt</c> names and their
/// <c>bos_token</c>) and <c>Qwen2_5OmniForConditionalGeneration.generate</c>'s sampling defaults. The folder's tokenizer comes along (the session
/// needs one; the talker never decodes text).
/// </remarks>
public sealed class Qwen25OmniTalkerImporter(TorchCheckpointOptions? torch = null) : IModelImporter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "qwen25_omni_talker";

    /// <summary>The importer's format name.</summary>
    public const string FormatName = "qwen25-omni-talker";

    /// <summary>The last path segment this importer opens (<c>&lt;release folder&gt;/talker</c>).</summary>
    public const string PathName = "talker";

    private const string Prefix = "talker.";
    private const string ThinkerEmbedding = "thinker.model.embed_tokens.weight";

    /// <inheritdoc/>
    public string Format => FormatName;

    /// <inheritdoc/>
    public int Priority => 20;

    /// <inheritdoc/>
    public bool CanOpen(string path) => Folder(path) is not null;

    /// <summary>Opens the talker of a release folder.</summary>
    /// <param name="path"><c>&lt;folder&gt;/talker</c>.</param>
    /// <exception cref="NotSupportedException">The path does not name the talker of a Qwen2.5-Omni folder with talker weights.</exception>
    public ModelSource Open(string path)
    {
        string dir = Folder(path) ?? throw new NotSupportedException(
            $"'{path}' is not '<folder>/{PathName}' of a Qwen2.5-Omni folder (config.json model_type qwen2_5_omni with talker_config, spk_dict.pt).");
        using var full = HfConfig.Load(dir);
        var talkerJson = full.Root.GetProperty("talker_config");
        using var config = HfConfig.Parse(talkerJson.GetRawText(), dir);
        var checkpoint = SafetensorsCheckpoint.Open(dir, torch);
        try
        {
            var decoder = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
            SafetensorsTensor? codecEmbedding = null;
            SafetensorsTensor? projection = null;
            SafetensorsTensor? projectionBias = null;
            foreach (var (name, tensor) in checkpoint.Tensors)
            {
                if (!name.StartsWith(Prefix, StringComparison.Ordinal))
                {
                    continue;
                }

                string local = name[Prefix.Length..];
                switch (local)
                {
                    case "model.embed_tokens.weight":
                        codecEmbedding = tensor;
                        break;
                    case "thinker_to_talker_proj.weight":
                        projection = tensor;
                        break;
                    case "thinker_to_talker_proj.bias":
                        projectionBias = tensor;
                        break;
                    case "codec_head.weight":
                        decoder["lm_head.weight"] = tensor;
                        break;
                    default:
                        if (local.StartsWith("model.", StringComparison.Ordinal) && !local.EndsWith(".inv_freq", StringComparison.Ordinal))
                        {
                            decoder[local] = tensor;
                        }
                        else if (!local.EndsWith(".inv_freq", StringComparison.Ordinal))
                        {
                            throw new NotSupportedException($"{dir}: unmapped talker tensor '{name}'.");
                        }

                        break;
                }
            }

            if (codecEmbedding is null || projection is null || projectionBias is null || !decoder.ContainsKey("lm_head.weight"))
            {
                throw new NotSupportedException($"{dir}: the checkpoint has no talker (talker.model.embed_tokens, talker.thinker_to_talker_proj, talker.codec_head): a thinker-only copy?");
            }

            if (!checkpoint.Tensors.TryGetValue(ThinkerEmbedding, out var thinkerEmbedding))
            {
                throw new NotSupportedException($"{dir}: the checkpoint has no '{ThinkerEmbedding}' (the talker's text bos / eos / pad rows).");
            }

            var mapping = new Qwen2VlHfMapping();
            var options = new HuggingFaceImportOptions();
            var md = new Dictionary<string, object>(mapping.MapHyperParameters(config, options), StringComparer.Ordinal);
            var weights = new Dictionary<string, WeightInfo>(mapping.MapWeights(config, decoder, options), StringComparer.Ordinal);
            int hidden = config.Int("hidden_size");
            int width = config.GetInt("embedding_size") ?? (int)codecEmbedding.Shape[1];
            if (codecEmbedding.Shape[1] != width || projection.Shape[1] != width || projection.Shape[0] != hidden)
            {
                throw new NotSupportedException($"{dir}: talker embedding [{string.Join(", ", codecEmbedding.Shape)}] / projection [{string.Join(", ", projection.Shape)}] do not match embedding_size {width} → hidden {hidden}.");
            }

            // Every input row is an embedding row the host computes: the graph's token table is one zero row.
            weights["token_embedding.weight"] = new WeightInfo
            {
                Name = "token_embedding.weight", Type = DataType.F32, Shape = new Shape(1, hidden), Source = new MemoryWeightSource(new byte[hidden * sizeof(float)]),
            };
            string a = Architecture + ".";
            weights[a + "codec_embedding.weight"] = codecEmbedding.ToWeightInfo().As(a + "codec_embedding.weight");
            weights[a + "projection.weight"] = projection.ToWeightInfo().As(a + "projection.weight");
            weights[a + "projection.bias"] = WeightValues.ToF32(projectionBias.ToWeightInfo(), a + "projection.bias");

            var (names, bos) = ReadVoices(Path.Combine(dir, Qwen25OmniToken2WavImporter.SpeakersFile), torch);
            int textEos = Int(talkerJson, "tts_text_end_token_id", 151861);
            int textPad = Int(talkerJson, "tts_text_pad_token_id", 151859);
            int[] textRows = [.. bos.Append(textEos).Append(textPad).Distinct()];
            var table = thinkerEmbedding.ToWeightInfo();
            if (table.Shape[1].Fixed != width || textRows.Any(id => id >= table.Shape[0].Fixed))
            {
                throw new NotSupportedException($"{dir}: the thinker embedding {table.Shape} does not hold the talker's text rows of width {width}.");
            }

            weights[a + "text_rows.weight"] = WeightValues.ToF32(table.GatherRows(a + "text_rows.weight", textRows.Select(id => ((long)id, 1L))), a + "text_rows.weight");

            HfTokenizerTranslator.AddTo(md, dir, full);
            md[CanonicalKeys.Architecture] = Architecture;
            md[CanonicalKeys.Name] = new DirectoryInfo(dir).Name + " talker";
            md[CanonicalKeys.SourceArchitecture] = "qwen2_5_omni";
            md[a + "embedding_size"] = width;
            md[a + "codec.pad"] = Int(talkerJson, "tts_codec_pad_token_id", 8292);
            md[a + "codec.bos"] = Int(talkerJson, "tts_codec_start_token_id", 8293);
            md[a + "codec.eos"] = Int(talkerJson, "tts_codec_end_token_id", 8294);
            md[a + "codec.mask"] = Int(talkerJson, "tts_codec_mask_token_id", 8296);
            md[a + "text.eos"] = textEos;
            md[a + "text.pad"] = textPad;
            md[a + "text_rows"] = textRows;
            md[a + "voices"] = names;
            md[a + "voice_bos"] = bos;

            // Qwen2_5OmniForConditionalGeneration.generate's talker defaults.
            md[a + "sampling.temperature"] = 0.9f;
            md[a + "sampling.top_k"] = 40;
            md[a + "sampling.top_p"] = 0.8f;
            md[a + "sampling.repetition_penalty"] = 1.05f;
            md[a + "max_codes"] = 4096;
            return new ModelSource
            {
                Format = FormatName,
                Architecture = Architecture,
                Metadata = md,
                Weights = weights,
                OwnedResources = [checkpoint],
                Path = path,
            };
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
    }

    // spk_dict.pt: {name: {"bos_token": int, "cond": ..., "ref_mel": ...}} → the voice names and their text bos ids, by name (as token2wav lists them).
    private static (string[] Names, int[] Bos) ReadVoices(string path, TorchCheckpointOptions? torch)
    {
        var options = TorchCheckpointOptions.CopyOf(torch);
        options.AllowPermuted = true;
        using var file = TorchCheckpointFile.Open(path, options);
        var names = new List<string>();
        var bos = new List<int>();
        foreach (var (key, value) in file.Integers.OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            const string Suffix = ".bos_token";
            if (key.EndsWith(Suffix, StringComparison.Ordinal))
            {
                names.Add(key[..^Suffix.Length]);
                bos.Add(checked((int)value));
            }
        }

        if (names.Count == 0)
        {
            throw new InvalidDataException($"{path} holds no voice with a bos_token.");
        }

        return ([.. names], [.. bos]);
    }

    // The release folder for <folder>/talker (config.json with model_type qwen2_5_omni and a talker_config, spk_dict.pt), else null.
    private static string? Folder(string path)
    {
        if (string.IsNullOrEmpty(path) || !string.Equals(Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)), PathName, StringComparison.Ordinal)
            || File.Exists(path))
        {
            return null;
        }

        string dir = Path.GetDirectoryName(Path.GetFullPath(path.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)))!;
        string config = Path.Combine(dir, "config.json");
        if (!File.Exists(config) || !File.Exists(Path.Combine(dir, Qwen25OmniToken2WavImporter.SpeakersFile)))
        {
            return null;
        }

        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(config));
            var root = doc.RootElement;
            return root.TryGetProperty("model_type", out var type) && type.ValueKind == JsonValueKind.String && type.GetString() == "qwen2_5_omni"
                && root.TryGetProperty("talker_config", out var talker) && talker.ValueKind == JsonValueKind.Object ? dir : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private static int Int(JsonElement e, string key, int fallback)
        => e.ValueKind == JsonValueKind.Object && e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : fallback;
}
