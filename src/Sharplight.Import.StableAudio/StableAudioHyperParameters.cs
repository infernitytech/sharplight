using System.Text.Json;
using Sharplight.Import.HuggingFace;
using Sharplight.Models;

namespace Sharplight.Import.StableAudio;

/// <summary>Translates a Stable Audio 3 <c>model_config.json</c> and the T5Gemma <c>config.json</c> into the canonical <c>stable_audio_3.*</c> keys.</summary>
internal static class StableAudioHyperParameters
{
    private const string A = StableAudioImporter.Architecture + ".";

    // StableAudioModel.generate decodes in chunks of 128 latent frames with 32 frames of overlap (AudioAutoencoder.decode_audio's defaults).
    private const int DecodeFrames = 128;
    private const int DecodeOverlap = 32;

    // SoftNormBottleneck.decode adds noise of 1e-3 times the latent scale in evaluation mode when noise_regularize is set.
    private const float LatentNoise = 1e-3f;

    /// <summary>Adds the canonical hyper-parameters.</summary>
    /// <param name="root">The parsed <c>model_config.json</c>.</param>
    /// <param name="text">The T5Gemma folder's <c>config.json</c>.</param>
    /// <param name="differential">Whether the diffusion transformer uses differential attention.</param>
    /// <param name="md">The canonical metadata being built.</param>
    /// <exception cref="NotSupportedException">The configuration uses an unsupported option.</exception>
    public static void Add(JsonElement root, HfConfig text, bool differential, Dictionary<string, object> md)
    {
        var model = root.GetProperty("model");
        var diffusion = model.GetProperty("diffusion");
        var dit = diffusion.GetProperty("config");
        var pretransform = model.GetProperty("pretransform").GetProperty("config");
        var encoder = pretransform.GetProperty("encoder").GetProperty("config");
        var decoder = pretransform.GetProperty("decoder").GetProperty("config");
        var conditioning = model.GetProperty("conditioning");

        string objective = diffusion.GetProperty("diffusion_objective").GetString()!;
        if (objective is not ("rectified_flow" or "rf_denoiser"))
        {
            throw new NotSupportedException($"Stable Audio 3: the diffusion objective '{objective}' is not supported.");
        }

        if (dit.Int("patch_size", 1) != 1 || dit.String("global_cond_type", "prepend") != "adaLN" || dit.String("timestep_features_type", "learned") != "expo"
            || dit.String("norm_type", "layer_norm") != "rms_norm" || dit.GetProperty("attn_kwargs").String("qk_norm", "none") != "rms")
        {
            throw new NotSupportedException("Stable Audio 3: only the adaLN diffusion transformer with RMS norms and exponential Fourier time features is supported.");
        }

        int sampleRate = root.GetProperty("sample_rate").GetInt32();
        int ratio = pretransform.GetProperty("downsampling_ratio").GetInt32();
        int width = dit.GetProperty("embed_dim").GetInt32();
        int heads = dit.GetProperty("num_heads").GetInt32();
        md[A + "objective"] = objective;
        md[A + "sample_rate"] = sampleRate;
        md[A + "audio_channels"] = root.GetProperty("audio_channels").GetInt32();
        md[A + "latent_channels"] = model.GetProperty("io_channels").GetInt32();
        md[A + "samples_per_frame"] = ratio;
        md[A + "max_frames"] = (int)(root.GetProperty("sample_size").GetInt64() / ratio);
        md[A + "frame_align"] = encoder.Int("chunk_size", 32) / encoder.GetProperty("strides")[0].GetInt32();
        md[A + "headroom_seconds"] = 6f;
        md[A + "hidden_size"] = width;
        md[A + "layer_count"] = dit.GetProperty("depth").GetInt32();
        md[A + "head_count"] = heads;
        md[A + "differential"] = differential;
        md[A + "memory_tokens"] = dit.Int("num_memory_tokens", 0);
        md[A + "rope_dims"] = Math.Max(width / heads / 2, 32);
        md[A + "time_features"] = dit.Int("timestep_features_dim", 256);
        md[A + "time_logsnr"] = dit.TryGetProperty("timestep_features_logsnr", out var logsnr) && logsnr.GetBoolean();
        md[A + "condition_width"] = conditioning.GetProperty("cond_dim").GetInt32();
        md[A + "local_channels"] = dit.Int("local_add_cond_dim", 0);
        md[A + "default_steps"] = objective == "rf_denoiser" ? 8 : 50;
        md[A + "default_guidance"] = objective == "rf_denoiser" ? 1f : 7f;
        AddConditioners(conditioning, md);
        AddSchedule(diffusion, md);
        AddDecoder(pretransform, decoder, md);
        AddTextEncoder(text, md);
    }

    private static void AddConditioners(JsonElement conditioning, Dictionary<string, object> md)
    {
        foreach (var c in conditioning.GetProperty("configs").EnumerateArray())
        {
            var config = c.GetProperty("config");
            switch (c.GetProperty("type").GetString())
            {
                case "t5gemma":
                    if (config.String("padding_mode", "zero") != "learned")
                    {
                        throw new NotSupportedException("Stable Audio 3: only the learned padding of the prompt conditioner is supported.");
                    }

                    md[A + "prompt_length"] = config.Int("max_length", 128);
                    break;
                case "number" when c.GetProperty("id").GetString() == "seconds_total":
                    md[A + "seconds.min"] = (float)config.Double("min_val", 0);
                    md[A + "seconds.max"] = (float)config.Double("max_val", 1);
                    break;
                default:
                    throw new NotSupportedException($"Stable Audio 3: the conditioner '{c.GetProperty("id").GetString()}' is not supported.");
            }
        }
    }

    // The sampling schedule: sampling_distribution_shift_options, by default the length-invariant log-SNR spacing of the package.
    private static void AddSchedule(JsonElement diffusion, Dictionary<string, object> md)
    {
        if (!diffusion.TryGetProperty("sampling_distribution_shift_options", out var options) || options.ValueKind != JsonValueKind.Object)
        {
            md[A + "schedule.type"] = "logsnr";
            md[A + "schedule.rate"] = 0f;
            md[A + "schedule.anchor_logsnr"] = -6.2f;
            md[A + "schedule.anchor_length"] = 2000f;
            md[A + "schedule.logsnr_end"] = 2f;
            return;
        }

        string type = options.String("type", "full");
        md[A + "schedule.type"] = type;
        switch (type)
        {
            case "none":
                break;
            case "logsnr":
                md[A + "schedule.rate"] = (float)options.Double("rate", 1);
                md[A + "schedule.anchor_logsnr"] = (float)options.Double("anchor_logsnr", -6.2);
                md[A + "schedule.anchor_length"] = (float)options.Double("anchor_length", 2000);
                md[A + "schedule.logsnr_end"] = (float)options.Double("logsnr_end", 2);
                break;
            case "flux":
                md[A + "schedule.min_length"] = (float)options.Double("min_length", 256);
                md[A + "schedule.max_length"] = (float)options.Double("max_length", 4096);
                md[A + "schedule.alpha_min"] = (float)options.Double("alpha_min", 1);
                md[A + "schedule.alpha_max"] = (float)options.Double("alpha_max", 1);
                break;
            case "full":
                if (options.TryGetProperty("use_sine", out var sine) && sine.GetBoolean())
                {
                    throw new NotSupportedException("Stable Audio 3: the sine variant of the sampling distribution shift is not supported.");
                }

                md[A + "schedule.min_length"] = (float)options.Double("min_length", 256);
                md[A + "schedule.max_length"] = (float)options.Double("max_length", 4096);
                md[A + "schedule.base_shift"] = (float)options.Double("base_shift", 0.5);
                md[A + "schedule.max_shift"] = (float)options.Double("max_shift", 1.15);
                break;
            default:
                throw new NotSupportedException($"Stable Audio 3: the sampling distribution shift '{type}' is not supported.");
        }
    }

    private static void AddDecoder(JsonElement pretransform, JsonElement decoder, Dictionary<string, object> md)
    {
        var mults = decoder.GetProperty("c_mults");
        var strides = decoder.GetProperty("strides");
        if (mults.GetArrayLength() != 1 || pretransform.GetProperty("pretransform").GetProperty("type").GetString() != "patched")
        {
            throw new NotSupportedException("Stable Audio 3: only the single-stage SAME decoder over a patched waveform is supported.");
        }

        var patched = pretransform.GetProperty("pretransform").GetProperty("config");
        if (patched.Int("oversampling", 1) != 1 || patched.Int("postfilter_channels", 0) != 0 || decoder.IsTrue("layer_scale") || decoder.IsTrue("conformer")
            || decoder.IsTrue("feat_scale") || decoder.IsTrue("cross_attn"))
        {
            throw new NotSupportedException("Stable Audio 3: this SAME decoder variant is not supported.");
        }

        var bottleneck = pretransform.GetProperty("bottleneck");
        md[A + "vae.width"] = decoder.GetProperty("channels").GetInt32() * mults[0].GetInt32();
        md[A + "vae.out_channels"] = decoder.GetProperty("out_channels").GetInt32();
        md[A + "vae.stride"] = strides[0].GetInt32();
        md[A + "vae.layer_count"] = decoder.GetProperty("transformer_depths")[0].GetInt32();
        md[A + "vae.head_dim"] = decoder.Int("dim_heads", 128);
        md[A + "vae.differential"] = !decoder.TryGetProperty("differential", out var differential) || differential.GetBoolean();
        md[A + "vae.dyt"] = !decoder.TryGetProperty("dyt", out var dyt) || dyt.GetBoolean();
        md[A + "vae.chunk_size"] = decoder.Int("chunk_size", 128);
        md[A + "vae.midpoint_shift"] = decoder.IsTrue("chunk_midpoint_shift");
        md[A + "vae.sliding_window"] = decoder.TryGetProperty("sliding_window", out var window) && window.ValueKind == JsonValueKind.Array
            ? window.EnumerateArray().Select(w => w.GetInt64()).ToArray()
            : Array.Empty<long>();
        md[A + "vae.sinusoidal_blocks"] = decoder.TryGetProperty("sinusoidal_blocks", out var sinusoidal) ? sinusoidal[0].GetInt32() : 0;
        md[A + "vae.mapping_kernel"] = decoder.IsTrue("conv_mapping") ? 3 : 1;
        md[A + "vae.patch_size"] = patched.GetProperty("patch_size").GetInt32();
        md[A + "vae.mask_noise"] = (float)decoder.Double("mask_noise", 0);
        md[A + "vae.latent_noise"] = bottleneck.GetProperty("config").IsTrue("noise_regularize") ? LatentNoise : 0f;
        md[A + "vae.soft_clip"] = pretransform.GetProperty("decoder").IsTrue("soft_clip");
        md[A + "vae.decode_frames"] = DecodeFrames;
        md[A + "vae.decode_overlap"] = DecodeOverlap;
    }

    private static void AddTextEncoder(HfConfig text, Dictionary<string, object> md)
    {
        var e = text.Root.GetProperty("encoder");
        if (e.String("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh")
        {
            throw new NotSupportedException("Stable Audio 3: only the tanh-approximated GELU of T5Gemma is supported.");
        }

        md[A + "text.hidden_size"] = e.GetProperty("hidden_size").GetInt32();
        md[A + "text.layer_count"] = e.GetProperty("num_hidden_layers").GetInt32();
        md[A + "text.intermediate_size"] = e.GetProperty("intermediate_size").GetInt32();
        md[A + "text.head_count"] = e.GetProperty("num_attention_heads").GetInt32();
        md[A + "text.kv_head_count"] = e.GetProperty("num_key_value_heads").GetInt32();
        md[A + "text.head_dim"] = e.GetProperty("head_dim").GetInt32();
        md[A + "text.norm_eps"] = (float)e.Double("rms_norm_eps", 1e-6);
        md[A + "text.rope_base"] = (float)e.Double("rope_theta", 10000);
        md[A + "text.softcap"] = (float)e.Double("attn_logit_softcapping", 0);
        md[A + "text.query_scale"] = (float)e.Double("query_pre_attn_scalar", e.GetProperty("head_dim").GetInt32());
        md[A + "text.sliding_window"] = e.Int("sliding_window", 0);
        md[A + "text.sliding_layers"] = e.TryGetProperty("layer_types", out var types)
            ? types.EnumerateArray().Select(t => t.GetString() == "sliding_attention" ? 1L : 0L).ToArray()
            : Array.Empty<long>();
    }
}
