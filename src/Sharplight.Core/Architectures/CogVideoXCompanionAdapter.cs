using System.Globalization;
using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// Loads a transformer-only CogVideoX checkpoint (GGUF or single safetensors in diffusers, ComfyUI or SAT names) with its companions: the
/// T5 encoder and its tokenizer (<see cref="AuxiliaryRoles.TextEncoder"/>) and the VAE (<see cref="AuxiliaryRoles.Vae"/>), each taken from
/// a complete <c>cogvideox</c> source (a CogVideoX diffusers folder; one folder may serve both roles; image-to-video needs an image-to-video
/// folder's VAE, which brings the encoder). A companion whose transformer has the file's layout (width, layers, channels, patches, offset
/// embedding, learned positions) also gives its transformer configuration (heads, positions, sample grid), scheduler and pipeline defaults,
/// which a transformer-only file does not record. The parts are merged into the canonical source, which <see cref="CogVideoXAdapter"/> builds,
/// so the model is rebuilt for other sizes and saved as one <c>.slm</c> like a complete checkpoint.
/// </summary>
internal sealed class CogVideoXCompanionAdapter : ICompositeModelAdapter
{
    private const string Prefix = CogVideoXAdapter.Architecture + ".";
    private const string Transformer = Prefix + "transformer.";

    /// <summary>Transformer keys a transformer-only file reads from its tensors (the companion's never replace them).</summary>
    private static readonly HashSet<string> s_ownTransformerKeys =
    [
        Transformer + "hidden_size", Transformer + "layer_count", Transformer + "latent_channels", Transformer + "patch_size", Transformer + "text_dim",
        Transformer + "out_channels", Transformer + "temporal_patch_size", Transformer + "ofs_dim", Transformer + "learned_positions",
    ];

    /// <inheritdoc/>
    public string Name => "CogVideoX with companion sources";

    /// <inheritdoc/>
    public bool CanLoad(ModelSourceSet sources)
    {
        ArgumentNullException.ThrowIfNull(sources);
        return sources.Primary.Architecture == CogVideoXAdapter.Architecture && sources.Auxiliary.Count > 0
            && sources.Auxiliary.All(pair => pair.Key is AuxiliaryRoles.TextEncoder or AuxiliaryRoles.Vae && pair.Value.Architecture == CogVideoXAdapter.Architecture);
    }

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options, ArchitectureCatalog architectures)
    {
        ArgumentNullException.ThrowIfNull(sources);
        var primary = sources.Primary;
        var metadata = new Dictionary<string, object>(primary.Metadata, StringComparer.Ordinal);
        var weights = new Dictionary<string, WeightInfo>(primary.Weights, StringComparer.Ordinal);
        var resources = new List<IDisposable>(primary.OwnedResources);
        foreach (var (role, source) in sources.Auxiliary)
        {
            if (role == AuxiliaryRoles.TextEncoder)
            {
                Take(source, weights, metadata, "text_encoder.", [Prefix + "text_encoder.", "tokenizer."]);
            }
            else
            {
                Take(source, weights, metadata, "vae.", [Prefix + "vae."]);
            }

            if (s_ownTransformerKeys.All(key => SameValue(source.Metadata, metadata, key)))
            {
                foreach (var (key, value) in source.Metadata)
                {
                    bool family = key.StartsWith(Transformer, StringComparison.Ordinal) && !s_ownTransformerKeys.Contains(key)
                        || key.StartsWith(Prefix + "default_", StringComparison.Ordinal) || key.StartsWith(Prefix + "scheduler.", StringComparison.Ordinal)
                        || key == Prefix + "frames_per_second";
                    if (family)
                    {
                        metadata[key] = value;
                    }
                }
            }

            resources.AddRange(source.OwnedResources);
        }

        var merged = new ModelSource
        {
            Format = primary.Format,
            Architecture = CogVideoXAdapter.Architecture,
            Metadata = metadata,
            Weights = weights,
            OwnedResources = resources,
            Path = primary.Path,
            FormatData = primary.FormatData,
            CompilationCaches = primary.CompilationCaches,
        };
        return new CogVideoXAdapter().Build(new ModelSourceSet { Primary = merged }, options);
    }

    /// <summary>Whether a layout key has the same value in both (missing keys take the transformer's defaults).</summary>
    private static bool SameValue(IReadOnlyDictionary<string, object> companion, IReadOnlyDictionary<string, object> own, string key)
        => Value(companion, key) == Value(own, key);

    private static string? Value(IReadOnlyDictionary<string, object> metadata, string key)
    {
        if (!metadata.TryGetValue(key, out var value))
        {
            value = key switch
            {
                Transformer + "out_channels" => metadata.GetValueOrDefault(Transformer + "latent_channels"),
                Transformer + "temporal_patch_size" => 1,
                Transformer + "ofs_dim" => 0,
                Transformer + "learned_positions" => false,
                _ => null,
            };
        }

        return Convert.ToString(value, CultureInfo.InvariantCulture);
    }

    /// <summary>Replaces the weights under <paramref name="weightPrefix"/> and the metadata under <paramref name="metadataPrefixes"/> with the companion's.</summary>
    private static void Take(ModelSource source, Dictionary<string, WeightInfo> weights, Dictionary<string, object> metadata, string weightPrefix,
        IReadOnlyList<string> metadataPrefixes)
    {
        foreach (string name in weights.Keys.Where(n => n.StartsWith(weightPrefix, StringComparison.Ordinal)).ToList())
        {
            weights.Remove(name);
        }

        foreach (var (name, weight) in source.Weights)
        {
            if (name.StartsWith(weightPrefix, StringComparison.Ordinal))
            {
                weights[name] = weight;
            }
        }

        foreach (string prefix in metadataPrefixes)
        {
            foreach (string key in metadata.Keys.Where(k => k.StartsWith(prefix, StringComparison.Ordinal)).ToList())
            {
                metadata.Remove(key);
            }

            foreach (var (key, value) in source.Metadata)
            {
                if (key.StartsWith(prefix, StringComparison.Ordinal))
                {
                    metadata[key] = value;
                }
            }
        }
    }
}
