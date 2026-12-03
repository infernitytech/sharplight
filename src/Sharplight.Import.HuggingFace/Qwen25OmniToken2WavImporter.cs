using System.Runtime.InteropServices;
using System.Text.Json;
using Sharplight.Import.PyTorch;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Opens the token2wav half of a Qwen2.5-Omni release folder (<c>Qwen/Qwen2.5-Omni-3B</c>, <c>-7B</c>; #870) as a model of architecture
/// <c>qwen25_omni_token2wav</c>: transformers' <c>Qwen2_5OmniToken2WavModel</c>, i.e. the DiT flow-matching mel generator
/// (<c>token2wav.code2wav_dit_model.*</c> → <c>dit.*</c>, with its ECAPA-TDNN speaker encoder) and the BigVGAN vocoder
/// (<c>token2wav.code2wav_bigvgan_model.*</c> → <c>bigvgan.*</c>), float32 as stored; the voices of <c>spk_dict.pt</c> (Chelsie, Ethan) become the
/// attachments <c>voices/{name}/condition.f32</c> (the x-vector) and <c>voices/{name}/reference_mel.f32</c> (the reference mel, frames × 80). The folder
/// itself opens as the thinker chat model (<see cref="Qwen25OmniHfMapping"/>), so this importer takes the folder's <c>spk_dict.pt</c> as its path.
/// </summary>
/// <remarks>Registered by <c>services.AddHuggingFaceImporter()</c>.</remarks>
public sealed class Qwen25OmniToken2WavImporter(HuggingFaceImportOptions? options = null, TorchCheckpointOptions? torch = null) : IModelImporter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "qwen25_omni_token2wav";

    /// <summary>The importer's format name.</summary>
    public const string FormatName = "qwen25-omni-token2wav";

    /// <summary>The file this importer opens (beside config.json and the safetensors shards).</summary>
    public const string SpeakersFile = "spk_dict.pt";

    private const string DitPrefix = "token2wav.code2wav_dit_model.";
    private const string BigVganPrefix = "token2wav.code2wav_bigvgan_model.";

    /// <inheritdoc/>
    public string Format => FormatName;

    /// <inheritdoc/>
    public int Priority => 20;

    /// <inheritdoc/>
    public bool CanOpen(string path) => Folder(path) is not null;

    /// <inheritdoc/>
    public ModelSource Open(string path) => Open(path, options, torch);

    /// <summary>Opens the token2wav model of a release folder.</summary>
    /// <param name="path">The folder's <c>spk_dict.pt</c>.</param>
    /// <param name="options">Import options, or <see langword="null"/> for the defaults.</param>
    /// <param name="torch">The configured pickle limits (<see cref="TorchCheckpointOptions"/> from the container), or <see langword="null"/> for the defaults.</param>
    /// <exception cref="NotSupportedException">The path is not the <c>spk_dict.pt</c> of a Qwen2.5-Omni folder with token2wav weights.</exception>
    public static ModelSource Open(string path, HuggingFaceImportOptions? options, TorchCheckpointOptions? torch = null)
    {
        options ??= HuggingFaceImportOptions.Default;
        string dir = Folder(path) ?? throw new NotSupportedException($"'{path}' is not the {SpeakersFile} of a Qwen2.5-Omni folder (config.json model_type qwen2_5_omni).");
        using var config = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "config.json")));
        var root = config.RootElement;
        var t2w = root.TryGetProperty("token2wav_config", out var t) && t.ValueKind == JsonValueKind.Object ? t
            : throw new NotSupportedException($"{dir}: config.json has no token2wav_config.");
        var dit = t2w.TryGetProperty("dit_config", out var d) ? d : default;
        var big = t2w.TryGetProperty("bigvgan_config", out var g) ? g : default;
        var checkpoint = SafetensorsCheckpoint.Open(dir, torch);
        try
        {
            var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
            foreach (var (name, tensor) in checkpoint.Tensors)
            {
                string? canonical = name.StartsWith(DitPrefix, StringComparison.Ordinal) ? "dit." + name[DitPrefix.Length..]
                    : name.StartsWith(BigVganPrefix, StringComparison.Ordinal) ? "bigvgan." + name[BigVganPrefix.Length..]
                    : null;

                // The rotary table is a buffer the release happens to store; the graph computes its own.
                if (canonical is null || canonical.EndsWith(".inv_freq", StringComparison.Ordinal))
                {
                    continue;
                }

                var info = tensor.ToWeightInfo();
                weights[canonical] = (info.Type == Tensors.DataType.F32 ? info : HfTransforms.ToF32(info, name)).As(canonical);
            }

            foreach (string required in new[] { "dit.proj_out.weight", "dit.text_embed.codec_embed.weight", "dit.input_embed.spk_encoder.fc.weight", "bigvgan.conv_pre.weight", "bigvgan.conv_post.weight" })
            {
                if (!weights.ContainsKey(required))
                {
                    throw new NotSupportedException($"{dir}: the checkpoint has no token2wav tensor for '{required}' (token2wav.* is missing: a thinker-only copy?).");
                }
            }

            string a = Architecture + ".";
            int hidden = Int(dit, "hidden_size", Int(dit, "dim", 1024));
            int heads = Int(dit, "num_attention_heads", Int(dit, "heads", 16));
            var md = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                [CanonicalKeys.Architecture] = Architecture,
                [CanonicalKeys.Name] = new DirectoryInfo(dir).Name + " token2wav",
                [CanonicalKeys.SourceArchitecture] = "qwen2_5_omni",
                [a + "dit.hidden_size"] = hidden,
                [a + "dit.layers"] = Int(dit, "num_hidden_layers", Int(dit, "depth", 22)),
                [a + "dit.heads"] = heads,
                [a + "dit.head_dim"] = Int(dit, "head_dim", hidden / heads),
                [a + "dit.ff_mult"] = Int(dit, "ff_mult", 2),
                [a + "dit.block_size"] = Int(dit, "block_size", 24),
                [a + "dit.look_ahead_layers"] = Ints(dit, "look_ahead_layers", [10]),
                [a + "dit.look_backward_layers"] = Ints(dit, "look_backward_layers", [0, 20]),
                [a + "dit.repeats"] = Int(dit, "repeats", 2),
                [a + "dit.mel_dim"] = Int(dit, "mel_dim", 80),
                [a + "dit.rope_theta"] = RopeTheta(dit),
                [a + "dit.max_frames"] = Int(dit, "max_position_embeddings", 32768),
                [a + "speaker.embedding"] = Int(dit, "enc_dim", 128),
                [a + "speaker.channels"] = Ints(dit, "enc_channels", [256, 256, 256, 256, 768]),
                [a + "speaker.kernels"] = Ints(dit, "enc_kernel_sizes", [5, 3, 3, 3, 1]),
                [a + "speaker.dilations"] = Ints(dit, "enc_dilations", [1, 2, 3, 4, 1]),
                [a + "speaker.attention_channels"] = Int(dit, "enc_attention_channels", 64),
                [a + "speaker.res2net_scale"] = Int(dit, "enc_res2net_scale", 2),
                [a + "speaker.se_channels"] = Int(dit, "enc_se_channels", 64),
                [a + "bigvgan.mel_dim"] = Int(big, "mel_dim", 80),
                [a + "bigvgan.upsample_initial_channel"] = Int(big, "upsample_initial_channel", 1536),
                [a + "bigvgan.upsample_rates"] = Ints(big, "upsample_rates", [5, 3, 2, 2, 2, 2]),
                [a + "bigvgan.upsample_kernel_sizes"] = Ints(big, "upsample_kernel_sizes", [11, 7, 4, 4, 4, 4]),
                [a + "bigvgan.resblock_kernel_sizes"] = Ints(big, "resblock_kernel_sizes", [3, 7, 11]),
                [a + "bigvgan.resblock_dilations"] = Dilations(big),
                [a + "sample_rate"] = 24000,

                // Qwen2_5OmniForConditionalGeneration.generate's token2wav call: DiT.sample's defaults.
                [a + "flow.steps"] = 10,
                [a + "flow.guidance"] = 0.5,
                [a + "flow.sway"] = -1.0,
            };

            var attachments = ReadSpeakers(Path.Combine(dir, SpeakersFile), Int(dit, "mel_dim", 80), torch);
            return new ModelSource
            {
                Format = FormatName,
                Architecture = Architecture,
                Metadata = md,
                Weights = weights,
                Attachments = attachments,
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

    // spk_dict.pt: {name: {"bos_token": int, "cond": f32 [1, enc_emb_dim], "ref_mel": f32 [1, frames, mel]}} → voices/{name}/{condition,reference_mel}.f32.
    private static Dictionary<string, IWeightSource> ReadSpeakers(string path, int melBins, TorchCheckpointOptions? torch)
    {
        var options = TorchCheckpointOptions.CopyOf(torch);
        options.AllowPermuted = true;
        using var file = TorchCheckpointFile.Open(path, options);
        var attachments = new Dictionary<string, IWeightSource>(StringComparer.Ordinal);
        foreach (var (name, entry) in file.Tensors)
        {
            int dot = name.LastIndexOf('.');
            if (dot <= 0)
            {
                continue;
            }

            string voice = name[..dot];
            string? part = name[(dot + 1)..] switch
            {
                "cond" => "condition.f32",
                "ref_mel" => "reference_mel.f32",
                _ => null,
            };
            if (part is null)
            {
                continue;
            }

            if (entry.DType != TorchDType.Float32)
            {
                throw new InvalidDataException($"{path}: '{name}' is {entry.DType}, float32 is expected.");
            }

            var bytes = new byte[entry.ByteLength];
            new TorchTensorWeightSource(file, entry).Read(0, bytes);

            // The releases store ref_mel as a transposed view ([1, 400, 80] over [80, 400] storage).
            var values = MemoryMarshal.Cast<byte, float>(bytes).ToArray();
            long[] shape = entry.Shape;
            if (entry.Permutation is { } permutation)
            {
                values = TorchPermutation.ToLogical<float>(values, entry.Shape, permutation);
                shape = [.. permutation.Select(axis => entry.Shape[axis])];
            }

            if (part == "reference_mel.f32" && shape[^1] != melBins)
            {
                throw new InvalidDataException($"{path}: '{name}' has {shape[^1]} mel bins, the DiT takes {melBins}.");
            }

            attachments[$"voices/{voice}/{part}"] = new MemoryWeightSource(MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
        }

        if (attachments.Count == 0)
        {
            throw new InvalidDataException($"{path} holds no voices (cond / ref_mel tensors).");
        }

        return attachments;
    }

    // The release folder for its spk_dict.pt (config.json with model_type qwen2_5_omni beside it), else null.
    private static string? Folder(string path)
    {
        if (!File.Exists(path) || !string.Equals(Path.GetFileName(path), SpeakersFile, StringComparison.Ordinal))
        {
            return null;
        }

        string dir = Path.GetDirectoryName(Path.GetFullPath(path))!;
        string config = Path.Combine(dir, "config.json");
        if (!File.Exists(config))
        {
            return null;
        }

        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(config));
            return doc.RootElement.TryGetProperty("model_type", out var type) && type.ValueKind == JsonValueKind.String && type.GetString() == "qwen2_5_omni" ? dir : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private static double RopeTheta(JsonElement dit)
    {
        if (dit.ValueKind == JsonValueKind.Object)
        {
            foreach (string key in new[] { "rope_parameters", "rope_scaling" })
            {
                if (dit.TryGetProperty(key, out var rope) && rope.ValueKind == JsonValueKind.Object && rope.TryGetProperty("rope_theta", out var theta) && theta.ValueKind == JsonValueKind.Number)
                {
                    return theta.GetDouble();
                }
            }

            if (dit.TryGetProperty("rope_theta", out var direct) && direct.ValueKind == JsonValueKind.Number)
            {
                return direct.GetDouble();
            }
        }

        return 10000.0;
    }

    private static int[] Dilations(JsonElement big)
    {
        if (big.ValueKind == JsonValueKind.Object && big.TryGetProperty("resblock_dilation_sizes", out var v) && v.ValueKind == JsonValueKind.Array)
        {
            var rows = v.EnumerateArray().Select(r => r.EnumerateArray().Select(x => x.GetInt32()).ToArray()).ToList();
            if (rows.Any(r => r.Length != 3))
            {
                throw new NotSupportedException("qwen2_5_omni token2wav: resblock_dilation_sizes rows must have three dilations.");
            }

            return [.. rows.SelectMany(r => r)];
        }

        return [1, 3, 5, 1, 3, 5, 1, 3, 5];
    }

    private static int Int(JsonElement e, string key, int fallback)
        => e.ValueKind == JsonValueKind.Object && e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : fallback;

    private static int[] Ints(JsonElement e, string key, int[] fallback)
        => e.ValueKind == JsonValueKind.Object && e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Array
            ? [.. v.EnumerateArray().Select(x => x.GetInt32())]
            : fallback;
}
