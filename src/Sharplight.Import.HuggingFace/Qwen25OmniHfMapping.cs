using System.Runtime.InteropServices;
using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Qwen2.5-Omni (HF <c>qwen2_5_omni</c>, class <c>Qwen2_5OmniModel</c> / <c>Qwen2_5OmniForConditionalGeneration</c>; #869) → canonical <c>decoder</c>: the
/// thinker only, as a chat model that takes audio and images. The thinker's Qwen2 language model (<c>thinker.model.*</c>, <c>thinker.lm_head</c>) with
/// sectioned M-RoPE (<c>mrope_section</c>; TMRoPE without video is Qwen2.5-VL's layout with every audio row on the next text position, which the chat audio
/// prompt gives) through <see cref="Qwen2VlHfMapping"/>'s rules, the Qwen2.5-VL vision tower (<c>thinker.visual.*</c>, placeholder <c>&lt;|IMAGE|&gt;</c>)
/// through <see cref="QwenVisionHfMapping"/>, and the audio tower (<c>thinker.audio_tower.*</c>, <c>Qwen2_5OmniAudioEncoder</c>) as the
/// <see cref="AudioTowerParameters.ChunkedWhisper"/> chat audio tower: Whisper's encoder over 2-s chunks (<c>n_window</c> · 2 frames) encoded on their own
/// (the sinusoid table of <c>SinusoidsPositionEmbedding</c>, not stored in the checkpoint, is computed here), the mean of every two rows, <c>ln_post</c> and
/// <c>proj</c>, behind Whisper's front end with the processor's 128 bins and window (<c>n_samples</c>, 300 s). The chat template's
/// <c>&lt;|audio_bos|&gt;&lt;|AUDIO|&gt;&lt;|audio_eos|&gt;</c> per recording becomes <c>&lt;|audio_bos|&gt;</c> + <c>&lt;|AUDIO|&gt;</c> × rows +
/// <c>&lt;|audio_eos|&gt;</c> (<c>audio.chat.*</c> keys). Videos (#964): the template's <c>&lt;|VIDEO|&gt;</c> (vision key <c>video.token</c>) with TMRoPE time
/// positions at <c>position_id_per_seconds</c> and the audio track interleaved in <c>seconds_per_chunk</c> chunks (<c>video.audio.*</c>,
/// <c>use_audio_in_video</c>; <see cref="Qwen35Multimodal"/>). The talker (<c>talker.*</c>) and the token2wav vocoder (<c>token2wav.*</c>) are separate models
/// (speech output): <see cref="Qwen25OmniTalkerImporter"/> opens <c>&lt;folder&gt;/talker</c>, <see cref="Qwen25OmniToken2WavImporter"/> the folder's
/// <c>spk_dict.pt</c>; the tower's unused <c>audio_bos_eos_token</c> table is not imported.
/// </summary>
internal sealed class Qwen25OmniHfMapping : IHfArchitectureMapping
{
    private const string ThinkerPrefix = "thinker.";
    private const string AudioPrefix = "thinker.audio_tower.";
    private const string AudioBegin = "<|audio_bos|>";
    private const string AudioRow = "<|AUDIO|>";
    private const string AudioEnd = "<|audio_eos|>";

    private readonly Qwen2VlHfMapping _text = new();

    /// <inheritdoc/>
    public string Architecture => _text.Architecture;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["qwen2_5_omni"];

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig config, HuggingFaceImportOptions options)
    {
        var md = new Dictionary<string, object>(_text.MapHyperParameters(config, options), StringComparer.Ordinal);
        if (QwenVisionHfMapping.VisionConfig(config) is not null)
        {
            // Video (#964): <|VIDEO|> per video; TMRoPE time positions at position_id_per_seconds, the audio track interleaved in seconds_per_chunk chunks.
            var thinker = config.Root.TryGetProperty("thinker_config", out var t) && t.ValueKind == JsonValueKind.Object ? t : config.Root;
            string v = Architecture + ".vision.";
            md[v + "image_token"] = "<|IMAGE|>";
            md[v + "video.token"] = "<|VIDEO|>";
            md[v + "video.positions_per_second"] = Float(thinker, "position_id_per_seconds", 25f);
            md[v + "video.audio.chunk_seconds"] = Float(thinker, "seconds_per_chunk", 2f);
            md[v + "video.audio.begin_token"] = AudioBegin;
            md[v + "video.audio.end_token"] = AudioEnd;
            md[v + "video.audio.row_token"] = AudioRow;
        }

        var audio = AudioConfig(config);
        var features = FeatureSettings.Read(config.Directory);
        string a = Architecture + ".audio.";
        string act = String(audio, "activation_function", "gelu");
        if (act != "gelu")
        {
            throw new NotSupportedException($"qwen2_5_omni: audio_config.activation_function '{act}' is not supported (gelu).");
        }

        if (audio.TryGetProperty("scale_embedding", out var scale) && scale.ValueKind == JsonValueKind.True)
        {
            throw new NotSupportedException("qwen2_5_omni: audio_config.scale_embedding true is not supported.");
        }

        md[a + "tower"] = AudioTowerParameters.ChunkedWhisper;
        md[a + "layer_count"] = Int(audio, "encoder_layers", 32);
        md[a + "hidden_size"] = Int(audio, "d_model", 1280);
        md[a + "head_count"] = Int(audio, "encoder_attention_heads", 20);
        md[a + "activation"] = "gelu";
        md[a + "mel_bins"] = Int(audio, "num_mel_bins", 128);
        md[a + "chunk_frames"] = 2 * Int(audio, "n_window", 100);
        md[a + "window_frames"] = features.ChunkSamples / features.HopLength;
        md[a + "pool_step"] = 2;
        md[a + "sample_rate"] = features.SampleRate;
        md[a + "fft_size"] = features.FftSize;
        md[a + "hop_length"] = features.HopLength;
        md[a + "chunk_samples"] = features.ChunkSamples;
        md[a + "chat.begin_token"] = AudioBegin;
        md[a + "chat.row_token"] = AudioRow;
        md[a + "chat.end_token"] = AudioEnd;
        md[a + "chat.marker"] = AudioBegin + AudioRow + AudioEnd;
        if (config.Root.TryGetProperty("talker_config", out var talker) && talker.ValueKind == JsonValueKind.Object)
        {
            // Speech output (#1029): the talker and token2wav (FindPairedModels) speak the thinker's answers.
            md[Architecture + "." + Qwen25OmniChatSpeech.TalkerKey] = true;
        }

        return md;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The release's own voice (#1029): <see cref="Vision.AuxiliaryRoles.SpeechGenerator"/> = the talker (<c>&lt;folder&gt;/talker</c>,
    /// <see cref="Qwen25OmniTalkerImporter"/>) and <see cref="Vision.AuxiliaryRoles.SpeechDecoder"/> = token2wav (the folder's <c>spk_dict.pt</c>,
    /// <see cref="Qwen25OmniToken2WavImporter"/>), when the folder has both (a <c>talker_config</c>, <c>spk_dict.pt</c> and, where the shard index lists them,
    /// <c>talker.*</c> and <c>token2wav.*</c> tensors).
    /// </remarks>
    public IReadOnlyDictionary<string, string> FindPairedModels(string directory)
    {
        var paired = new Dictionary<string, string>(StringComparer.Ordinal);
        string talker = Path.Combine(directory, Qwen25OmniTalkerImporter.PathName);
        string speakers = Path.Combine(directory, Qwen25OmniToken2WavImporter.SpeakersFile);
        if (!new Qwen25OmniTalkerImporter().CanOpen(talker) || !new Qwen25OmniToken2WavImporter().CanOpen(speakers) || !IndexLists(directory, "talker.", "token2wav."))
        {
            return paired;
        }

        paired[Vision.AuxiliaryRoles.SpeechGenerator] = talker;
        paired[Vision.AuxiliaryRoles.SpeechDecoder] = speakers;
        return paired;
    }

    // Whether the shard index (when there is one) has tensors with every prefix (a thinker-only export has no talker / token2wav).
    private static bool IndexLists(string directory, params string[] prefixes)
    {
        string index = Path.Combine(directory, "model.safetensors.index.json");
        if (!File.Exists(index))
        {
            return true;
        }

        using var doc = JsonDocument.Parse(File.ReadAllText(index));
        if (!doc.RootElement.TryGetProperty("weight_map", out var map) || map.ValueKind != JsonValueKind.Object)
        {
            return true;
        }

        var names = map.EnumerateObject().Select(p => p.Name).ToList();
        return prefixes.All(prefix => names.Exists(n => n.StartsWith(prefix, StringComparison.Ordinal)));
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig config, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        // The thinker's language model and vision tower under the names the Qwen2.5-VL mapping takes; the talker and token2wav stay out.
        var thinker = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        var audio = new List<(string Name, SafetensorsTensor Tensor)>();
        var unmapped = new List<string>();
        foreach (var (name, tensor) in tensors)
        {
            if (name.StartsWith(AudioPrefix, StringComparison.Ordinal))
            {
                string local = name[AudioPrefix.Length..];
                if (local.StartsWith("audio_bos_eos_token.", StringComparison.Ordinal))
                {
                    continue;
                }

                if (AudioName(local) is { } canonical)
                {
                    audio.Add((canonical, tensor));
                }
                else
                {
                    unmapped.Add(name);
                }
            }
            else if (name.StartsWith(ThinkerPrefix, StringComparison.Ordinal))
            {
                thinker[name[ThinkerPrefix.Length..]] = tensor;
            }
            else if (!name.StartsWith("talker.", StringComparison.Ordinal) && !name.StartsWith("token2wav.", StringComparison.Ordinal))
            {
                unmapped.Add(name);
            }
        }

        if (unmapped.Count > 0)
        {
            throw new NotSupportedException($"qwen2_5_omni: unmapped tensors: {string.Join(", ", unmapped.Take(8))}{(unmapped.Count > 8 ? ", ..." : "")}.");
        }

        var weights = new Dictionary<string, WeightInfo>(_text.MapWeights(config, thinker, options), StringComparer.Ordinal);
        foreach (var (name, tensor) in audio)
        {
            var info = tensor.ToWeightInfo();
            // Norms and biases f32 (as the other audio towers), matrices and convolutions as stored.
            var w = info.Shape.Rank == 1 ? WeightValues.ToF32(info, name) : WeightTransforms.Plain(info, name);
            weights[w.Name] = w;
        }

        foreach (string required in new[] { "audio.conv.0.weight", "audio.conv.1.weight", "audio.output_norm.weight", "audio.projector.weight" })
        {
            if (!weights.ContainsKey(required))
            {
                throw new NotSupportedException($"qwen2_5_omni: the checkpoint has no audio tower tensor for '{required}' (thinker.audio_tower.*).");
            }
        }

        int width = Int(AudioConfig(config), "d_model", 1280);
        int positions = Int(AudioConfig(config), "max_source_positions", 1500);
        weights["audio.position_embedding.weight"] = SinusoidTable("audio.position_embedding.weight", positions, width);
        return weights;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, IWeightSource> MapAttachments(HfConfig config, string directory)
    {
        int mels = Int(AudioConfig(config), "num_mel_bins", 128);
        var features = FeatureSettings.Read(directory);
        return new Dictionary<string, IWeightSource>(StringComparer.Ordinal)
        {
            [SpeechRecognitionDescription.MelFiltersAttachment] = new MemoryWeightSource(
                () => MemoryMarshal.AsBytes(SlaneyMelFilterBank.Create(mels, features.FftSize, features.SampleRate).AsSpan()).ToArray()),
        };
    }

    /// <summary>
    /// transformers' <c>SinusoidsPositionEmbedding(length, channels)</c> (Whisper's <c>sinusoids</c>): [length, channels], sines then cosines of
    /// t · exp(-ln(10000) / (channels / 2 - 1) · i), computed in float32 as torch does.
    /// </summary>
    internal static WeightInfo SinusoidTable(string name, int length, int channels)
    {
        int half = channels / 2;
        return WeightInfo.Derived(name, Tensors.DataType.F32, new Tensors.Shape(length, channels), () =>
        {
            float increment = (float)(Math.Log(10000) / (half - 1));
            var inv = new float[half];
            for (int i = 0; i < half; i++)
            {
                inv[i] = MathF.Exp(-increment * i);
            }

            var values = new float[length * channels];
            for (int t = 0; t < length; t++)
            {
                for (int i = 0; i < half; i++)
                {
                    float x = t * inv[i];
                    values[(t * channels) + i] = MathF.Sin(x);
                    values[(t * channels) + half + i] = MathF.Cos(x);
                }
            }

            return WeightValues.ToBytes(values);
        });
    }

    /// <summary>The canonical name of a tensor below <c>thinker.audio_tower.</c>, or null.</summary>
    private static string? AudioName(string local)
    {
        string[] parts = local.Split('.');
        string kind = parts[^1];
        if (kind is not ("weight" or "bias"))
        {
            return null;
        }

        string module = string.Join('.', parts[..^1]);
        string? canonical = module switch
        {
            "conv1" => "conv.0",
            "conv2" => "conv.1",
            "ln_post" => "output_norm",
            "proj" => "projector",
            _ when parts.Length == 4 && parts[0] == "layers" => parts[2] switch
            {
                "self_attn_layer_norm" => $"layers.{parts[1]}.input_norm",
                "final_layer_norm" => $"layers.{parts[1]}.post_attention_norm",
                "fc1" => $"layers.{parts[1]}.mlp.up",
                "fc2" => $"layers.{parts[1]}.mlp.down",
                _ => null,
            },
            _ when parts.Length == 5 && parts[0] == "layers" && parts[2] == "self_attn" => parts[3] switch
            {
                "q_proj" => $"layers.{parts[1]}.attention.q",
                "k_proj" => $"layers.{parts[1]}.attention.k",
                "v_proj" => $"layers.{parts[1]}.attention.v",
                "out_proj" => $"layers.{parts[1]}.attention.o",
                _ => null,
            },
            _ => null,
        };
        return canonical is null ? null : $"audio.{canonical}.{kind}";
    }

    private static JsonElement AudioConfig(HfConfig config)
    {
        var root = config.Root;
        if (root.TryGetProperty("thinker_config", out var thinker) && thinker.TryGetProperty("audio_config", out var nested) && nested.ValueKind == JsonValueKind.Object)
        {
            return nested;
        }

        return root.TryGetProperty("audio_config", out var audio) && audio.ValueKind == JsonValueKind.Object
            ? audio
            : throw new NotSupportedException("qwen2_5_omni: config.json has no thinker_config.audio_config.");
    }

    private static int Int(JsonElement e, string key, int fallback)
        => e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : fallback;

    private static float Float(JsonElement e, string key, float fallback)
        => e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? (float)v.GetDouble() : fallback;

    private static string String(JsonElement e, string key, string fallback)
        => e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() ?? fallback : fallback;

    /// <summary>The log-mel settings of <c>preprocessor_config.json</c> (Qwen2.5-Omni: 16 kHz, n_fft 400, hop 160, n_samples 4,800,000 = 300 s).</summary>
    private readonly record struct FeatureSettings(int SampleRate, int FftSize, int HopLength, int ChunkSamples)
    {
        public static FeatureSettings Read(string directory)
        {
            string path = Path.Combine(directory, "preprocessor_config.json");
            if (!File.Exists(path))
            {
                return new FeatureSettings(16000, 400, 160, 4800000);
            }

            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            var s = doc.RootElement;
            int rate = Int(s, "sampling_rate", 16000);
            int samples = Int(s, "n_samples", 0);
            if (samples == 0)
            {
                samples = Int(s, "chunk_length", 300) * rate;
            }

            return new FeatureSettings(rate, Int(s, "n_fft", 400), Int(s, "hop_length", 160), samples);
        }
    }
}
