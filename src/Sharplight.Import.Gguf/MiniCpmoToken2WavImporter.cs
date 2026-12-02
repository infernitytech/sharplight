using Sharplight.Models;

namespace Sharplight.Import.Gguf;

/// <summary>
/// Opens openbmb's token2wav GGUF set of MiniCPM-o 4.5 (<c>openbmb/MiniCPM-o-4_5-gguf</c>, folder <c>token2wav-gguf/</c>) as one model of
/// architecture <c>minicpmo_token2wav</c>: <c>encoder.gguf</c> (<c>upsample_encoder_v2</c>, names under <c>flow.encoder.</c>), <c>flow_extra.gguf</c>
/// (token embedding, speaker and encoder projections, under <c>flow.</c>), <c>flow_matching.gguf</c> (the DiT estimator, under <c>flow.decoder.</c>),
/// <c>hifigan2.gguf</c> (CosyVoice 2's HiFT with the weight norms folded, under <c>hift.</c>) and <c>prompt_cache.gguf</c>, the built-in voice:
/// its x-vector and the keys, values and convolution rows the voice's prompt left in the flow (attachments <c>voices/default/*</c>; the cache's
/// <c>n_timesteps</c> fixes the flow's Euler steps). Every file stores float32 tensors; the data are shared zero-copy from the mapped files.
/// </summary>
/// <remarks>Opens the folder or any of its five files. Registered by <c>services.AddGgufImporter()</c>.</remarks>
public sealed class MiniCpmoToken2WavImporter : IModelImporter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "minicpmo_token2wav";

    private static readonly (string File, string Architecture, string Prefix)[] s_parts =
    [
        ("encoder.gguf", "upsample_encoder_v2", "flow.encoder."),
        ("flow_extra.gguf", "flow_extra", "flow."),
        ("flow_matching.gguf", "flow_matching", "flow.decoder."),
        ("hifigan2.gguf", "hifigan2", "hift."),
    ];

    private const string PromptCacheFile = "prompt_cache.gguf";
    private const string CachePrefix = "prompt_cache.";

    // prompt_cache.gguf tensor → voice part (see MiniCpmoToken2WavAdapter).
    private static readonly (string Tensor, string Part)[] s_voiceParts =
    [
        ("spk_cb", "speaker.f32"),
        ("conformer_cnn_cache", "conformer_cnn.f32"),
        ("conformer_att_cache", "conformer_kv.f32"),
        ("estimator_cnn_cache", "estimator_cnn.f32"),
        ("estimator_att_cache", "estimator_kv.f32"),
    ];

    /// <inheritdoc/>
    /// <remarks>
    /// Not "gguf": <see cref="ModelImporterCatalog"/> keeps one importer per format, so sharing the name dropped the plain GGUF importer
    /// from every host (#851).
    /// </remarks>
    public string Format => "minicpmo-token2wav-gguf";

    /// <inheritdoc/>
    /// <remarks>Above the plain GGUF importer, which cannot open these files alone.</remarks>
    public int Priority => 10;

    /// <inheritdoc/>
    public bool CanOpen(string path) => Folder(path) is not null;

    /// <inheritdoc/>
    ModelSource IModelImporter.Open(string path) => Open(path);

    /// <summary>Opens the token2wav GGUF set.</summary>
    /// <param name="path">The <c>token2wav-gguf</c> folder or one of its files.</param>
    /// <exception cref="InvalidDataException">A file is missing or not what its name says.</exception>
    public static ModelSource Open(string path)
    {
        string folder = Folder(path) ?? throw new InvalidDataException($"{path} is not openbmb's token2wav GGUF set (encoder, flow_extra, flow_matching, hifigan2 and prompt_cache .gguf).");
        var owned = new List<IDisposable>();
        try
        {
            var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
            foreach (var (file, architecture, prefix) in s_parts)
            {
                var gguf = GgufFile.Open(Path.Combine(folder, file));
                owned.Add(gguf);
                if (gguf.Architecture != architecture)
                {
                    throw new InvalidDataException($"{gguf.Path}: expected general.architecture '{architecture}', got '{gguf.Architecture}'.");
                }

                foreach (var tensor in gguf.Tensors)
                {
                    if (!weights.TryAdd(prefix + tensor.Name, tensor.ToWeightInfo().As(prefix + tensor.Name)))
                    {
                        throw new InvalidDataException($"{gguf.Path}: two tensors map to '{prefix}{tensor.Name}'.");
                    }
                }
            }

            var cache = GgufFile.Open(Path.Combine(folder, PromptCacheFile));
            owned.Add(cache);
            var tensors = cache.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
            var attachments = new Dictionary<string, IWeightSource>(StringComparer.Ordinal);
            foreach (var (tensor, part) in s_voiceParts)
            {
                if (!tensors.TryGetValue(CachePrefix + tensor, out var info) || info.DataType != Tensors.DataType.F32)
                {
                    throw new InvalidDataException($"{cache.Path}: missing the f32 tensor '{CachePrefix}{tensor}'.");
                }

                attachments[$"voices/default/{part}"] = info.CreateSource();
            }

            string a = Architecture + ".";
            var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                [CanonicalKeys.Architecture] = Architecture,
                ["general.name"] = "MiniCPM-o 4.5 token2wav",
                [a + "flow_steps"] = Convert.ToInt32(cache.Metadata.GetValueOrDefault("mtmd.prompt_cache.n_timesteps", 5), System.Globalization.CultureInfo.InvariantCulture),
                [a + "pre_lookahead"] = Convert.ToInt32(cache.Metadata.GetValueOrDefault("mtmd.prompt_cache.pre_lookahead", 3), System.Globalization.CultureInfo.InvariantCulture),
                [a + "guidance"] = 0.7,
            };
            return new ModelSource
            {
                Format = "gguf",
                Architecture = Architecture,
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

    // The folder holding the set, for the folder itself or one of its files; null when it is not one.
    private static string? Folder(string path)
    {
        string? folder = Directory.Exists(path) ? path
            : File.Exists(path) && path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ? Path.GetDirectoryName(Path.GetFullPath(path)) : null;
        if (folder is null || !File.Exists(Path.Combine(folder, PromptCacheFile)))
        {
            return null;
        }

        if (File.Exists(path) && Path.GetFileName(path) is var name && name != PromptCacheFile && s_parts.All(p => p.File != name))
        {
            return null;
        }

        return s_parts.All(p => File.Exists(Path.Combine(folder, p.File))) ? folder : null;
    }
}
