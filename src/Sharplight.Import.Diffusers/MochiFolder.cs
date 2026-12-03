using Sharplight.Import.PyTorch;
using System.Text.Json;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// Reads a diffusers Mochi pipeline folder (genmo/mochi-1-preview: <c>transformer/</c> with a <c>MochiTransformer3DModel</c>, <c>vae/</c>
/// with an <c>AutoencoderKLMochi</c>, <c>text_encoder/</c> (T5 v1.1 XXL), <c>tokenizer/</c> (T5 as a bare <c>spiece.model</c>),
/// <c>scheduler/</c> (<c>FlowMatchEulerDiscreteScheduler</c> with inverted σ)) into the canonical <c>mochi</c> source. Only the VAE's
/// decoder is read (text-to-video); the patch embedding's kernel is flattened to a linear and the decoder's linears become 1×1 kernels.
/// </summary>
internal static class MochiFolder
{
    /// <summary>The canonical architecture id (the <c>MochiAdapter</c>'s).</summary>
    public const string Architecture = "mochi";

    /// <summary>Metadata key prefix.</summary>
    public const string Prefix = Architecture + ".";
    private const string TextEncoderPrefix = "text_encoder.";

    /// <summary>Whether the folder holds a Mochi transformer.</summary>
    /// <param name="path">A directory.</param>
    public static bool IsFolder(string path)
    {
        string config = Path.Combine(path, "transformer", "config.json");
        if (!File.Exists(config))
        {
            return false;
        }

        using var document = JsonDocument.Parse(File.ReadAllBytes(config));
        return document.RootElement.String("_class_name", "") == "MochiTransformer3DModel";
    }

    /// <summary>Opens the folder as a canonical source.</summary>
    /// <param name="path">The pipeline folder.</param>
    /// <param name="torch">The configured pickle limits for PyTorch files, or <see langword="null"/> for the defaults.</param>
    public static ModelSource Open(string path, TorchCheckpointOptions? torch)
    {
        var tensors = new CheckpointTensors(torch);
        var resources = new List<IDisposable>();
        try
        {
            var transformerConfig = ReadJson(Path.Combine(path, "transformer", "config.json"));
            var vaeConfig = ReadJson(Path.Combine(path, "vae", "config.json"));
            CheckSupported(transformerConfig, vaeConfig);
            foreach (string component in (string[])["transformer", "vae"])
            {
                if (HasWeights(path, component))
                {
                    DiffusersFolder.AddComponent(tensors, path, component);
                }
            }

            var weights = new CanonicalWeights();
            foreach (var (name, weight) in tensors.Tensors)
            {
                int dot = name.IndexOf('.');
                string component = name[..dot];
                string rest = name[(dot + 1)..];
                if (component == "transformer")
                {
                    string canonical = "transformer." + rest;
                    weights.Add(canonical, rest == "patch_embed.proj.weight"
                        ? weight.As(canonical, new Shape(weight.Shape[0].Fixed, weight.Shape.Elements() / weight.Shape[0].Fixed))
                        : weight);
                }
                else if (rest.StartsWith("decoder.", StringComparison.Ordinal))
                {
                    // Only the decoder: text-to-video does not encode.
                    string canonical = "vae." + rest;
                    weights.Add(canonical, weight.Shape.Rank switch
                    {
                        5 => Conv3dKernels.FoldTimeTaps(canonical, weight),
                        2 => weight.As(canonical, new Shape(weight.Shape[0].Fixed, weight.Shape[1].Fixed, 1, 1)),
                        _ => weight,
                    });
                }
            }

            resources.AddRange(tensors.Resources);
            var t5 = HasWeights(path, "text_encoder")
                ? FluxSource.AddT5Folder(Path.Combine(path, "text_encoder"), Path.Combine(path, "tokenizer"), weights, resources, torch, TextEncoderPrefix)
                : new Dictionary<string, object>();
            var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                [CanonicalKeys.Name] = Path.GetFileName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(path))),
                [CanonicalKeys.Architecture] = Architecture,
            };
            AddTransformerConfig(metadata, transformerConfig);
            AddVaeConfig(metadata, vaeConfig);
            AddScheduler(path, metadata);
            metadata[Prefix + "text_encoder.prompt_length"] = transformerConfig.Int("max_sequence_length", 256);
            // MochiPipeline's defaults: 848×480, 19 frames, 64 steps, guidance 4.5; Mochi 1 is trained at 30 frames per second.
            metadata[Prefix + "default_width"] = 848;
            metadata[Prefix + "default_height"] = 480;
            metadata[Prefix + "default_frames"] = 19;
            metadata[Prefix + "frames_per_second"] = 30.0;
            metadata[Prefix + "default_steps"] = 64;
            metadata[Prefix + "default_guidance"] = 4.5;
            const string encoder = "encoder_decoder.";
            foreach (var (key, value) in t5)
            {
                if (key.StartsWith(encoder, StringComparison.Ordinal))
                {
                    metadata[Prefix + "text_encoder." + key[encoder.Length..]] = value;
                }
                else if (key.StartsWith("tokenizer.", StringComparison.Ordinal))
                {
                    metadata[key] = value;
                }
            }

            return new ModelSource
            {
                Format = ModelFormats.Diffusers,
                Architecture = Architecture,
                Metadata = metadata,
                Weights = weights.Weights,
                OwnedResources = resources,
                Path = path,
            };
        }
        catch
        {
            tensors.DisposeAll();
            foreach (var resource in resources.Except(tensors.Resources))
            {
                resource.Dispose();
            }

            throw;
        }
    }

    private static void CheckSupported(JsonElement transformer, JsonElement vae)
    {
        if (transformer.String("activation_fn", "swiglu") != "swiglu" || transformer.String("qk_norm", "rms_norm") != "rms_norm"
            || transformer.Int("time_embed_dim", 256) != 256)
        {
            throw new NotSupportedException("Not supported yet: a Mochi transformer with other activations, q / k norms or timestep embedding than Mochi 1.");
        }

        if (vae.String("act_fn", "silu") is not ("silu" or "swish"))
        {
            throw new NotSupportedException("Not supported yet: a Mochi VAE with another activation than SiLU.");
        }
    }

    private static void AddTransformerConfig(Dictionary<string, object> metadata, JsonElement config)
    {
        string t = Prefix + "transformer.";
        int latent = config.Int("in_channels", 12);
        metadata[t + "latent_channels"] = latent;
        metadata[t + "out_channels"] = config.TryGetProperty("out_channels", out var outChannels) && outChannels.ValueKind == JsonValueKind.Number
            ? outChannels.GetInt32()
            : latent;
        metadata[t + "head_count"] = config.Int("num_attention_heads", 24);
        metadata[t + "head_dim"] = config.Int("attention_head_dim", 128);
        metadata[t + "layer_count"] = config.Int("num_layers", 48);
        metadata[t + "patch_size"] = config.Int("patch_size", 2);
        metadata[t + "text_width"] = config.Int("pooled_projection_dim", 1536);
        metadata[t + "text_dim"] = config.Int("text_embed_dim", 4096);
        // MochiCombinedTimestepCaptionEmbedding fixes the pooler's heads at 8.
        metadata[t + "pool_heads"] = 8;
    }

    private static void AddVaeConfig(Dictionary<string, object> metadata, JsonElement config)
    {
        string v = Prefix + "vae.";
        metadata[v + "latent_channels"] = config.Int("latent_channels", 12);
        metadata[v + "scaling_factor"] = config.Float("scaling_factor", 1f);
        metadata[v + "temporal_expansions"] = Ints(config, "temporal_expansions", [1, 2, 3]);
        metadata[v + "spatial_expansions"] = Ints(config, "spatial_expansions", [2, 2, 2]);
        metadata[v + "latents_mean"] = Floats(config, "latents_mean");
        metadata[v + "latents_std"] = Floats(config, "latents_std");
    }

    /// <summary>The scheduler: Euler on Mochi's linear-quadratic levels (the adapter's fixed choice); the source config is kept as an attachment.</summary>
    private static void AddScheduler(string path, Dictionary<string, object> metadata)
    {
        string s = Prefix + "scheduler.";
        string file = Path.Combine(path, "scheduler", "scheduler_config.json");
        if (!File.Exists(file))
        {
            return;
        }

        var config = ReadJson(file);
        if (config.String("_class_name", "") != "FlowMatchEulerDiscreteScheduler" || !config.Bool("invert_sigmas", true) || config.Bool("use_dynamic_shifting", false))
        {
            throw new NotSupportedException("Not supported yet: a Mochi pipeline with another scheduler than FlowMatchEulerDiscreteScheduler with inverted σ.");
        }

        metadata[s + "train_steps"] = config.Int("num_train_timesteps", 1000);
        metadata[s + "shift"] = (double)config.Float("shift", 1f);
        metadata[s + "source_config"] = File.ReadAllText(file);
    }

    private static int[] Ints(JsonElement config, string name, int[] fallback)
        => config.TryGetProperty(name, out var array) && array.ValueKind == JsonValueKind.Array ? [.. array.EnumerateArray().Select(e => e.GetInt32())] : fallback;

    private static float[] Floats(JsonElement config, string name)
        => config.TryGetProperty(name, out var array) && array.ValueKind == JsonValueKind.Array
            ? [.. array.EnumerateArray().Select(e => (float)e.GetDouble())]
            : throw new NotSupportedException($"Not supported yet: a Mochi VAE config without {name}.");

    private static bool HasWeights(string path, string component)
        => Directory.Exists(Path.Combine(path, component)) && Directory.EnumerateFiles(Path.Combine(path, component), "*.safetensors").Any();

    private static JsonElement ReadJson(string file)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(file));
        return document.RootElement.Clone();
    }
}
