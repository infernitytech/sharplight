using System.Runtime.InteropServices;
using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// MiniCPM-o 2.6's audio input (#780): <c>apm.*</c> (openbmb's <c>MiniCPMWhisperEncoder</c>, HF <c>WhisperEncoder</c> names, Whisper-medium) and
/// <c>audio_projection_layer.linear{1,2}</c> → the canonical <see cref="AudioTowerParameters.PooledWhisper"/> tower under <c>decoder.audio.*</c> / <c>audio.*</c>,
/// the same tower <c>MiniCpmoAudioGgufMapping</c> gives for 4.5's audio GGUF (openbmb publishes none for 2.6): <c>get_audio_embedding</c> with the
/// <c>config.audio_chunk_length</c> (1 s = 50 rows) chunk mask, projector, then an average pool of <c>config.audio_pool_step</c> rows (2 for 2.6), and
/// <c>WhisperFeatureExtractor</c>'s front end (80 Slaney bins, n_fft 400, hop 160, 30-s windows at 16 kHz). <c>DecoderAdapter</c> adds it
/// as the model's chat audio tower (<c>LlmModel.CreateAudioPrompts</c>, #777). 2.6's <c>chat</c> (checked against its remote code, #847) writes one
/// <c>&lt;|audio_start|&gt;</c> <c>&lt;unk&gt;</c> × rows <c>&lt;|audio_end|&gt;</c> group per second of audio (<c>chunk_input=True</c>, 25 rows) and renders
/// prompts with audio with its built-in <c>default_tts_chat_template</c> (no system prompt, generation prompt ending in <c>&lt;|tts_bos|&gt;</c>), not
/// with the tokenizer's template: keys <c>audio.chat.chunked</c> and <c>audio.chat.template</c>. 4.5's tokenizer template has <c>use_tts_template</c> and
/// its <c>chat</c> one group per recording, the layout's default.
/// </summary>
internal sealed partial class MiniCpmVResamplerHfMapping
{
    private const string AudioTowerPrefix = "apm.";
    private const string AudioProjectorPrefix = "audio_projection_layer.linear";
    private const int AudioSampleRate = 16000;
    private const int AudioFftSize = 400;
    private const int AudioHopLength = 160;
    private const int AudioWindowSamples = 480000;

    /// <summary>Whether the release has the audio tower: MiniCPM-o (<c>minicpmo</c>) with an <c>audio_config</c> and <c>init_audio</c> not false.</summary>
    /// <param name="c">The configuration.</param>
    internal static bool HasAudio(HfConfig c)
        => c.ModelType == "minicpmo" && c.Root.TryGetProperty("audio_config", out var ac) && ac.ValueKind == JsonValueKind.Object
            && !(c.Root.TryGetProperty("init_audio", out var init) && init.ValueKind == JsonValueKind.False);

    /// <summary>The audio tower's canonical keys (<c>{architecture}.audio.*</c>).</summary>
    /// <param name="c">The configuration of a release with <see cref="HasAudio"/>.</param>
    /// <param name="architecture">The canonical architecture.</param>
    internal static IReadOnlyDictionary<string, object> AudioHyperParameters(HfConfig c, string architecture)
    {
        var ac = c.Root.GetProperty("audio_config");
        int Int(string k, int fallback) => ac.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : fallback;
        // MiniCPMWhisperEncoder is transformers' WhisperEncoder; the config omits what equals WhisperConfig's defaults (whisper-medium spells all out).
        string act = ac.TryGetProperty("activation_function", out var af) && af.GetString() is { } name ? name : "gelu";
        if (act != "gelu")
        {
            throw new NotSupportedException($"minicpmo: audio_config.activation_function '{act}' is not supported (gelu).");
        }

        double chunkSeconds = c.Root.TryGetProperty("audio_chunk_length", out var cl) && cl.ValueKind == JsonValueKind.Number ? cl.GetDouble() : 1.0;
        // One second is 100 mel frames, 50 rows after the stride-2 convolution.
        int chunkRows = (int)Math.Round(chunkSeconds * AudioSampleRate / AudioHopLength / 2);
        string a = architecture + ".audio.";
        var keys = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "tower"] = AudioTowerParameters.PooledWhisper,
            [a + "layer_count"] = Int("encoder_layers", 32),
            [a + "hidden_size"] = Int("d_model", 1280),
            [a + "head_count"] = Int("encoder_attention_heads", 20),
            // The projector's activation (MultiModalProjector: ReLU); the encoder MLP stays GELU.
            [a + "activation"] = "relu",
            [a + "mel_bins"] = Int("num_mel_bins", 80),
            [a + "window_frames"] = 2 * Int("max_source_positions", 1500),
            [a + "pool_step"] = c.GetInt("audio_pool_step") ?? 2,
            [a + "attention_chunk_rows"] = chunkRows,
            [a + "sample_rate"] = AudioSampleRate,
            [a + "fft_size"] = AudioFftSize,
            [a + "hop_length"] = AudioHopLength,
            [a + "chunk_samples"] = AudioWindowSamples,
        };
        // MiniCPM-o 2.6's chat(): chunk_input=True and default_tts_chat_template for prompts with audio (#847); 4.5's keeps the layout's defaults.
        if (Release(c) is { TextModelType: "qwen2" })
        {
            keys[a + "chat.chunked"] = true;
            keys[a + "chat.template"] = MiniCpmo26ChatSpeech.TtsChatTemplate;
        }

        return keys;
    }

    /// <summary>The front end's filter bank (<c>WhisperFeatureExtractor</c>: Slaney mel scale and normalization, 0-8 kHz).</summary>
    /// <param name="c">The configuration of a release with <see cref="HasAudio"/>.</param>
    internal static IReadOnlyDictionary<string, IWeightSource> AudioAttachments(HfConfig c)
    {
        var ac = c.Root.GetProperty("audio_config");
        int mels = ac.TryGetProperty("num_mel_bins", out var m) && m.ValueKind == JsonValueKind.Number ? m.GetInt32() : 80;
        return new Dictionary<string, IWeightSource>(StringComparer.Ordinal)
        {
            [SpeechRecognitionDescription.MelFiltersAttachment] = new MemoryWeightSource(
                () => MemoryMarshal.AsBytes(SlaneyMelFilterBank.Create(mels, AudioFftSize, AudioSampleRate).AsSpan()).ToArray()),
        };
    }

    /// <summary>Whether <paramref name="name"/> belongs to the audio tower or its projector.</summary>
    /// <param name="name">The checkpoint's tensor name.</param>
    internal static bool IsAudioTensor(string name)
        => name.StartsWith(AudioTowerPrefix, StringComparison.Ordinal) || name.StartsWith(AudioProjectorPrefix, StringComparison.Ordinal);

    /// <summary>Maps the audio tower's and projector's tensors of <paramref name="tensors"/> (others are ignored).</summary>
    /// <param name="tensors">The checkpoint's tensors.</param>
    /// <exception cref="NotSupportedException">An audio tensor has no canonical counterpart, or the tower is missing.</exception>
    internal static Dictionary<string, WeightInfo> MapAudioWeights(IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var unmapped = new List<string>();
        foreach (var (name, tensor) in tensors)
        {
            if (!IsAudioTensor(name))
            {
                continue;
            }

            if (AudioName(name) is not { } canonical)
            {
                unmapped.Add(name);
                continue;
            }

            var info = tensor.ToWeightInfo();
            // The position table is gathered (an activation, f32 as Voxtral's); biases and norms f32; matrices and convolutions as stored.
            var w = canonical == "audio.position_embedding.weight" ? WeightValues.ToF32(info, canonical) : WeightTransforms.Plain(info, canonical);
            weights[w.Name] = w;
        }

        if (unmapped.Count > 0)
        {
            throw new NotSupportedException($"minicpmo: unmapped audio tensors: {string.Join(", ", unmapped.Take(8))}{(unmapped.Count > 8 ? ", ..." : "")}.");
        }

        foreach (string required in new[] { "audio.conv.0.weight", "audio.position_embedding.weight", "audio.projector.1.weight", "audio.projector.2.weight" })
        {
            if (!weights.ContainsKey(required))
            {
                throw new NotSupportedException($"minicpmo: the checkpoint has no audio tower tensor for '{required}' (apm.* / audio_projection_layer.*; init_audio false in config.json imports without audio).");
            }
        }

        return weights;
    }

    /// <summary>The canonical name of an <c>apm.*</c> / <c>audio_projection_layer.*</c> tensor, or null.</summary>
    private static string? AudioName(string name)
    {
        if (name.StartsWith(AudioProjectorPrefix, StringComparison.Ordinal))
        {
            // linear1 / linear2 → projector.1 / projector.2
            string rest = name[AudioProjectorPrefix.Length..];
            return rest is "1.weight" or "1.bias" or "2.weight" or "2.bias" ? "audio.projector." + rest : null;
        }

        string[] parts = name[AudioTowerPrefix.Length..].Split('.');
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
            "embed_positions" when kind == "weight" => "position_embedding",
            "layer_norm" => "output_norm",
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
}
