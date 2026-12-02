using System.Text.Json;
using Sharplight.ImageGeneration;
using Sharplight.Models;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// Reads a diffusers CogVideoX pipeline folder (<c>transformer/</c> with a <c>CogVideoXTransformer3DModel</c>, <c>vae/</c> with an
/// <c>AutoencoderKLCogVideoX</c>, <c>text_encoder/</c> (T5 v1.1 XXL), <c>tokenizer/</c> (T5, also as a bare <c>spiece.model</c>),
/// <c>scheduler/</c> (<c>CogVideoXDDIMScheduler</c> / <c>CogVideoXDPMScheduler</c>)) into the canonical <c>cogvideox</c> source: CogVideoX
/// 2B (sinusoidal positions) and 5B (3-D RoPE) text-to-video. CogVideoX 1.5 (temporal patches) and the image-to-video transformers
/// (learned positions, offset embeddings) are rejected by name.
/// </summary>
internal static class CogVideoXFolder
{
    /// <summary>The canonical architecture id (the <c>CogVideoXAdapter</c>'s).</summary>
    public const string Architecture = "cogvideox";

    /// <summary>
    /// Latent-to-RGB preview factors of the CogVideoX VAE ([17, 3] row-major: 16 channel rows over raw (unscaled) latents, then the bias),
    /// fitted by least squares on the 2B release's VAE (the 5B's has the same weights) with tools/fit-cogvideox-latent-rgb.py (#767).
    /// </summary>
    internal static readonly float[] RawRgbFactors =
    [
        0.3695f, 0.3962f, 0.3334f,
        0.0112f, -0.0016f, 0.0159f,
        -0.0051f, -0.0094f, -0.0013f,
        -0.0237f, 0.0232f, -0.0383f,
        0.0374f, -0.0454f, 0.0150f,
        -0.0062f, -0.0035f, 0.0004f,
        -0.0050f, 0.0011f, -0.0136f,
        0.2504f, -0.1832f, 0.0409f,
        0.0222f, -0.0222f, 0.0375f,
        -0.0011f, 0.0087f, 0.0081f,
        -0.0534f, -0.0028f, 0.0440f,
        -0.0063f, 0.0241f, 0.0062f,
        0.0006f, -0.0104f, 0.0073f,
        -0.0103f, -0.0558f, 0.0643f,
        -0.0102f, -0.0112f, -0.0037f,
        -0.1228f, -0.0472f, 0.2845f,
        -0.1109f, -0.4259f, -0.0611f,
    ];

    /// <summary>Metadata key prefix.</summary>
    public const string Prefix = Architecture + ".";
    private const string TextEncoderPrefix = "text_encoder.";

    /// <summary>Whether the folder holds a CogVideoX transformer.</summary>
    /// <param name="path">A directory.</param>
    public static bool IsFolder(string path)
    {
        string config = Path.Combine(path, "transformer", "config.json");
        if (!File.Exists(config))
        {
            return false;
        }

        using var document = JsonDocument.Parse(File.ReadAllBytes(config));
        return document.RootElement.String("_class_name", "") == "CogVideoXTransformer3DModel";
    }

    /// <summary>Opens the folder as a canonical source.</summary>
    /// <param name="path">The pipeline folder.</param>
    public static ModelSource Open(string path)
    {
        var tensors = new CheckpointTensors();
        var resources = new List<IDisposable>();
        try
        {
            var transformerConfig = ReadJson(Path.Combine(path, "transformer", "config.json"));
            var vaeConfig = ReadJson(Path.Combine(path, "vae", "config.json"));
            CheckSupported(transformerConfig);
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
                    weights.Add("transformer." + rest, weight);
                }
                else if (rest.StartsWith("decoder.", StringComparison.Ordinal))
                {
                    // Only the decoder: text-to-video does not encode.
                    string canonical = "vae." + rest;
                    weights.Add(canonical, weight.Shape.Rank == 5 ? Conv3dKernels.FoldTimeTaps(canonical, weight) : weight);
                }
            }

            resources.AddRange(tensors.Resources);
            var t5 = HasWeights(path, "text_encoder")
                ? FluxSource.AddT5Folder(Path.Combine(path, "text_encoder"), Path.Combine(path, "tokenizer"), weights, resources, TextEncoderPrefix)
                : new Dictionary<string, object>();
            var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                [CanonicalKeys.Name] = Path.GetFileName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(path))),
                [CanonicalKeys.Architecture] = Architecture,
            };
            AddTransformerConfig(metadata, transformerConfig);
            AddVaeConfig(metadata, vaeConfig);
            AddScheduler(path, metadata);
            AddDefaults(metadata, transformerConfig.Int("sample_width", 90), transformerConfig.Int("sample_height", 60), transformerConfig.Int("sample_frames", 49),
                transformerConfig.Int("max_text_seq_length", 226));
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
                Format = "diffusers",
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

    /// <summary>The pipeline defaults (720×480, 49 frames at 8 fps, 50 steps, guidance 6, static guidance) and the text length.</summary>
    internal static void AddDefaults(Dictionary<string, object> metadata, int sampleWidth, int sampleHeight, int sampleFrames, int textLength)
    {
        metadata[Prefix + "text_encoder.prompt_length"] = textLength;
        metadata[Prefix + "default_width"] = sampleWidth * 8;
        metadata[Prefix + "default_height"] = sampleHeight * 8;
        metadata[Prefix + "default_frames"] = sampleFrames;
        metadata[Prefix + "frames_per_second"] = 8.0;
        metadata[Prefix + "default_steps"] = 50;
        metadata[Prefix + "default_guidance"] = 6.0;
        metadata[Prefix + "default_dynamic_guidance"] = false;
    }

    private static void CheckSupported(JsonElement config)
    {
        if (config.TryGetProperty("patch_size_t", out var temporal) && temporal.ValueKind == JsonValueKind.Number)
        {
            throw new NotSupportedException("Not supported yet: CogVideoX 1.5 (temporal patches); CogVideoX 2B and 5B text-to-video are supported.");
        }

        if (config.Bool("use_learned_positional_embeddings", false) || config.TryGetProperty("ofs_embed_dim", out var ofs) && ofs.ValueKind == JsonValueKind.Number
            || config.Int("in_channels", 16) != config.Int("out_channels", 16))
        {
            throw new NotSupportedException("Not supported yet: CogVideoX image-to-video; CogVideoX 2B and 5B text-to-video are supported.");
        }
    }

    internal static void AddTransformerConfig(Dictionary<string, object> metadata, JsonElement config)
    {
        string t = Prefix + "transformer.";
        int heads = config.Int("num_attention_heads", 30);
        metadata[t + "latent_channels"] = config.Int("in_channels", 16);
        metadata[t + "head_count"] = heads;
        metadata[t + "hidden_size"] = heads * config.Int("attention_head_dim", 64);
        metadata[t + "layer_count"] = config.Int("num_layers", 30);
        metadata[t + "patch_size"] = config.Int("patch_size", 2);
        metadata[t + "text_dim"] = config.Int("text_embed_dim", 4096);
        metadata[t + "norm_eps"] = config.Float("norm_eps", 1e-5f);
        metadata[t + "rotary"] = config.Bool("use_rotary_positional_embeddings", false);
        metadata[t + "sample_width"] = config.Int("sample_width", 90);
        metadata[t + "sample_height"] = config.Int("sample_height", 60);
        metadata[t + "temporal_compression"] = config.Int("temporal_compression_ratio", 4);
        metadata[t + "spatial_interpolation_scale"] = config.Float("spatial_interpolation_scale", 1.875f);
        metadata[t + "temporal_interpolation_scale"] = config.Float("temporal_interpolation_scale", 1f);
        if (config.String("activation_fn", "gelu-approximate") != "gelu-approximate" || config.String("timestep_activation_fn", "silu") != "silu"
            || !config.Bool("flip_sin_to_cos", true) || config.Int("freq_shift", 0) != 0)
        {
            throw new NotSupportedException("Not supported yet: a CogVideoX transformer with other activations or timestep embedding than CogVideoX 2B / 5B.");
        }
    }

    private static void AddVaeConfig(Dictionary<string, object> metadata, JsonElement config)
    {
        string v = Prefix + "vae.";
        int levels = config.TryGetProperty("block_out_channels", out var blocks) && blocks.ValueKind == JsonValueKind.Array ? blocks.GetArrayLength() : 4;
        metadata[v + "latent_channels"] = config.Int("latent_channels", 16);
        metadata[v + "scaling_factor"] = config.Float("scaling_factor", 1.15258426f);
        metadata[v + "groups"] = config.Int("norm_num_groups", 32);
        metadata[v + "temporal_compression"] = (int)config.Float("temporal_compression_ratio", 4f);
        metadata[v + "spatial_compression"] = 1 << (levels - 1);
        // diffusers' tiles: half the VAE's sample size (240 × 360 pixels for 720 × 480).
        metadata[v + "tile_sample_height"] = config.Int("sample_height", 480) / 2;
        metadata[v + "tile_sample_width"] = config.Int("sample_width", 720) / 2;
        float scaling = config.Float("scaling_factor", 1.15258426f);
        if (config.Int("latent_channels", 16) == 16 && config.Int("in_channels", 3) == 3)
        {
            // The factors map raw latents; previews see model latents (raw × scaling factor).
            metadata[v + "latent_rgb_factors"] = RawRgbFactors.Select((f, i) => i < 16 * 3 ? f / scaling : f).ToArray();
        }

        if (config.Bool("use_post_quant_conv", false))
        {
            throw new NotSupportedException("Not supported yet: a CogVideoX VAE with a post-quantization convolution.");
        }
    }

    /// <summary>CogVideoX's DDIM / DPM scheduler: v-prediction on scaled-linear betas with the SNR shift and zero terminal SNR.</summary>
    /// <param name="path">The pipeline folder, or null for the defaults.</param>
    /// <param name="metadata">The metadata to add to.</param>
    internal static void AddScheduler(string? path, Dictionary<string, object> metadata)
    {
        string s = Prefix + "scheduler.";
        string file = path is null ? "" : Path.Combine(path, "scheduler", "scheduler_config.json");
        bool present = path is not null && File.Exists(file);
        var config = present ? ReadJson(file) : default;
        metadata[s + "sampler"] = present && config.String("_class_name", "") == "CogVideoXDPMScheduler" ? Samplers.CogVideoXDpm : Samplers.CogVideoXDdim;
        metadata[s + "train_steps"] = present ? config.Int("num_train_timesteps", 1000) : 1000;
        metadata[s + "beta_start"] = present ? config.Float("beta_start", 0.00085f) : 0.00085f;
        metadata[s + "beta_end"] = present ? config.Float("beta_end", 0.012f) : 0.012f;
        metadata[s + "beta_schedule"] = present ? config.String("beta_schedule", "scaled_linear") : "scaled_linear";
        metadata[s + "prediction_type"] = present ? config.String("prediction_type", "v_prediction") : "v_prediction";
        metadata[s + "timestep_spacing"] = present ? config.String("timestep_spacing", "trailing") : "trailing";
        metadata[s + "zero_terminal_snr"] = !present || config.Bool("rescale_betas_zero_snr", true);
        metadata[s + "set_alpha_to_one"] = !present || config.Bool("set_alpha_to_one", true);
        metadata[s + "snr_shift_scale"] = (double)(present ? config.Float("snr_shift_scale", 3f) : 3f);
        if (present)
        {
            metadata[s + "source_config"] = File.ReadAllText(file);
        }
    }

    private static bool HasWeights(string path, string component)
        => Directory.Exists(Path.Combine(path, component)) && Directory.EnumerateFiles(Path.Combine(path, component), "*.safetensors").Any();

    private static JsonElement ReadJson(string file)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(file));
        return document.RootElement.Clone();
    }
}
