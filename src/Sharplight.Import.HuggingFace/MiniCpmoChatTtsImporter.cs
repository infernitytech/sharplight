using System.Text.Json;
using Sharplight.Import.PyTorch;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// MiniCPM-o 2.6's speech output (#995): the <c>tts.*</c> part of openbmb/MiniCPM-o-2_6 (<c>ConditionalChatTTS</c>, a ChatTTS decoder conditioned on the
/// LLM) and its Vocos vocoder (<c>assets/Vocos.pt</c>), mapped onto the canonical <see cref="ModelSource"/> of architecture <see cref="Architecture"/>
/// (built by <c>MiniCpmoChatTtsAdapter</c>). The folder holds the release's <c>config.json</c> (<c>tts_config</c> of model type <c>conditional_chattts</c>),
/// safetensors with the <c>tts.*</c> tensors and no <c>llm.*</c> ones (the TTS cut out of the checkpoint, as openbmb splits 4.5's GGUFs: the whole
/// checkpoint folder stays the chat model's), <c>assets/Vocos.pt</c> (or <c>Vocos.pt</c>) and <c>assets/chattts_tokenizer/tokenizer.json</c> (the
/// ChatTTS BERT WordPiece tokenizer the spoken text goes through).
/// </summary>
/// <remarks>
/// Weights (prefix <c>chattts.</c>): the Llama (<c>layers.{i}.{input_norm,attention.{q,k,v,o},post_attention_norm,mlp.{gate,up,down}}.weight</c>,
/// <c>output_norm.weight</c>), the four code heads with their weight norm folded and stacked into <c>head.weight</c> [4 · 626, 768], the embeddings
/// (<c>emb_text.weight</c>, <c>emb_code.{k}.weight</c>), the speaker projector (<c>projector.linear{1,2}.{weight,bias}</c>), and the DVAE's decoding half
/// (<c>dvae.vq.{g}.project_out.{weight,bias}</c> of the grouped residual FSQ, <c>dvae.decoder.*</c>, <c>dvae.out_conv.weight</c>, <c>dvae.coef</c> [100]);
/// the DVAE's encoder (voices from recordings) is left out. Vocos' weights keep their names under <c>vocoder.</c>. Hyper-parameters: <c>chattts.*</c>
/// from <c>tts_config</c> with <c>ConditionalChatTTSConfig</c>'s defaults, <c>vocos.*</c> from the remote code's <c>initialize_vocos</c>.
/// </remarks>
internal sealed class MiniCpmoChatTtsImporter : IModelImporter
{
    /// <summary>The canonical architecture id (and format id).</summary>
    public const string Architecture = "minicpmo_chattts";

    private const string Source = "tts.";
    private const string Target = "chattts.";
    private const string VocoderPrefix = "vocoder.";

    private readonly TorchCheckpointOptions? _torch;

    /// <summary>Creates the importer.</summary>
    /// <param name="torch">The configured pickle limits for <c>Vocos.pt</c>, or <see langword="null"/> for the defaults.</param>
    public MiniCpmoChatTtsImporter(TorchCheckpointOptions? torch = null)
    {
        _torch = torch;
    }

    /// <inheritdoc/>
    public string Format => "minicpmo-chattts";

    /// <inheritdoc/>
    public int Priority => 30;

    /// <inheritdoc/>
    public bool CanOpen(string path)
    {
        try
        {
            return Locate(path) is not null;
        }
        catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException or JsonException)
        {
            return false;
        }
    }

    /// <inheritdoc/>
    public ModelSource Open(string path)
    {
        var located = Locate(path) ?? throw new NotSupportedException(
            $"'{path}' is not a MiniCPM-o 2.6 TTS folder (config.json with tts_config, safetensors with tts.* and no llm.* tensors, assets/Vocos.pt, assets/chattts_tokenizer).");
        string folder = located.Folder;
        var owned = new List<IDisposable>();
        try
        {
            var tensors = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
            foreach (string file in located.Files)
            {
                var opened = SafetensorsFile.Open(file);
                owned.Add(opened);
                foreach (var (name, tensor) in opened.Tensors)
                {
                    if (name.StartsWith(Source, StringComparison.Ordinal))
                    {
                        tensors[name[Source.Length..]] = tensor;
                    }
                }
            }

            using var config = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "config.json")));
            var tts = config.RootElement.GetProperty("tts_config");
            var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                [CanonicalKeys.Architecture] = Architecture,
                [CanonicalKeys.Name] = Path.GetFileName(folder.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)),
            };
            int layers = Int(tts, "num_hidden_layers", 20);
            int hidden = Int(tts, "hidden_size", 768);
            int vq = Int(tts, "num_vq", 4);
            int codes = Int(tts, "num_audio_tokens", 626);
            void Set(string key, object value) => metadata[Target + key] = value;
            Set("layers", layers);
            Set("hidden_size", hidden);
            Set("intermediate_size", Int(tts, "intermediate_size", 3072));
            Set("heads", Int(tts, "num_attention_heads", 12));
            Set("max_positions", Int(tts, "max_position_embeddings", 4096));
            Set("rope_base", 10000f);   // LlamaConfig's defaults: the remote code passes neither rope_theta nor rms_norm_eps
            Set("eps", 1e-6f);
            Set("llm_dim", Int(tts, "llm_dim", 2560));
            Set("num_vq", vq);
            Set("audio_tokens", codes);
            Set("text_tokens", Int(tts, "num_text_tokens", 21178));
            Set("mel_bins", Int(tts, "num_mel_bins", 100));
            Set("spk_emb_token", Int(tts, "spk_emb_token_id", 21143));
            Set("speaker_embeddings", Int(tts, "num_spk_embs", 1));
            Set("audio_bos_token", Int(tts, "audio_bos_token_id", 21132));
            Set("text_reserved", Int(tts, "streaming_text_reserved_len", 300));
            Set("text_chunk", Int(tts, "streaming_text_chunk_size", 10));
            Set("audio_chunk", Int(tts, "streaming_audio_chunk_size", 50));
            Set("top_p", Float(tts, "top_p", 0.7f));
            Set("top_k", Int(tts, "top_k", 20));
            Set("repetition_penalty", Float(tts, "repetition_penalty", 1f));
            if (!Bool(tts, "use_speaker_embedding", true) || !Bool(tts, "use_mlp", true) || !Bool(tts, "streaming", true))
            {
                throw new NotSupportedException("MiniCPM-o TTS: only the release's form (speaker embedding through the MLP projector, streaming text mask) is supported.");
            }

            var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
            void Map(string from, string to, bool f32 = false)
            {
                var tensor = tensors.TryGetValue(from, out var t) ? t : throw new InvalidDataException($"MiniCPM-o TTS: tts.{from} is missing.");
                var info = tensor.ToWeightInfo();
                weights[Target + to] = f32 ? WeightValues.ToF32(info, Target + to) : info.As(Target + to);
            }

            for (int i = 0; i < layers; i++)
            {
                string s = $"model.layers.{i}.";
                string d = $"layers.{i}.";
                Map(s + "input_layernorm.weight", d + "input_norm.weight", f32: true);
                Map(s + "post_attention_layernorm.weight", d + "post_attention_norm.weight", f32: true);
                Map(s + "self_attn.q_proj.weight", d + "attention.q.weight");
                Map(s + "self_attn.k_proj.weight", d + "attention.k.weight");
                Map(s + "self_attn.v_proj.weight", d + "attention.v.weight");
                Map(s + "self_attn.o_proj.weight", d + "attention.o.weight");
                Map(s + "mlp.gate_proj.weight", d + "mlp.gate.weight");
                Map(s + "mlp.up_proj.weight", d + "mlp.up.weight");
                Map(s + "mlp.down_proj.weight", d + "mlp.down.weight");
            }

            Map("model.norm.weight", "output_norm.weight", f32: true);
            Map("emb_text.weight", "emb_text.weight");
            for (int k = 0; k < vq; k++)
            {
                Map($"emb_code.{k}.weight", $"emb_code.{k}.weight");
            }

            weights[Target + "head.weight"] = FoldedHeads(Target + "head.weight", tensors, vq, codes, hidden);
            foreach (string part in new[] { "linear1", "linear2" })
            {
                Map($"projector.{part}.weight", $"projector.{part}.weight");
                Map($"projector.{part}.bias", $"projector.{part}.bias", f32: true);
            }

            for (int g = 0; ; g++)
            {
                string q = $"dvae.vq_layer.quantizer.rvqs.{g}.project_out.";
                if (!tensors.ContainsKey(q + "weight"))
                {
                    Set("dvae_groups", g);
                    break;
                }

                Map(q + "weight", $"dvae.vq.{g}.project_out.weight", f32: true);
                Map(q + "bias", $"dvae.vq.{g}.project_out.bias", f32: true);
            }

            int blocks = 0;
            foreach (var (name, tensor) in tensors)
            {
                if (name.StartsWith("dvae.decoder.", StringComparison.Ordinal))
                {
                    bool matrix = tensor.Shape.Length > 1;
                    Map(name, name, f32: !matrix);
                    if (name.EndsWith(".coef", StringComparison.Ordinal))
                    {
                        blocks++;
                    }
                }
            }

            Set("dvae_blocks", blocks);
            Map("dvae.out_conv.weight", "dvae.out_conv.weight");
            var coef = tensors["dvae.coef"].ToWeightInfo();
            weights[Target + "dvae.coef"] = WeightValues.ToF32(coef, Target + "dvae.coef", new Shape(coef.Shape.Elements()));

            var vocos = SafetensorsFile.OpenTorch(located.Vocos, _torch);
            owned.Add(vocos);
            foreach (var (name, tensor) in vocos.Tensors)
            {
                if (tensor.Type is not null && !name.StartsWith("feature_extractor.", StringComparison.Ordinal) && !name.EndsWith(".window", StringComparison.Ordinal))
                {
                    weights[VocoderPrefix + name] = tensor.ToWeightInfo().As(VocoderPrefix + name);
                }
            }

            // initialize_vocos: VocosBackbone(100, 512, 1536, 8 layers), ISTFTHead(n_fft 1024, hop 256, padding 'same'), 24 kHz.
            metadata["vocos.layers"] = vocos.Tensors.Keys.Count(k => k.StartsWith("backbone.convnext.", StringComparison.Ordinal) && k.EndsWith(".gamma", StringComparison.Ordinal));
            metadata["vocos.fft_size"] = 1024;
            metadata["vocos.hop_length"] = 256;
            metadata["vocos.sample_rate"] = 24000;
            HfTokenizerTranslator.AddFromFile(metadata, located.Tokenizer, Path.GetDirectoryName(located.Tokenizer)!, HfConfig.Parse("{}", Path.GetDirectoryName(located.Tokenizer)!));
            return new ModelSource
            {
                Format = Format,
                Architecture = Architecture,
                Metadata = metadata,
                Weights = weights,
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

    // head_code.{k}: weight_norm over the rows (g · v / ‖v‖ per output code), the four heads stacked into one [vq · codes, hidden] f32 matrix.
    private static WeightInfo FoldedHeads(string name, Dictionary<string, SafetensorsTensor> tensors, int vq, int codes, int hidden)
    {
        var parts = new (SafetensorsTensor Gain, SafetensorsTensor Direction)[vq];
        for (int k = 0; k < vq; k++)
        {
            string p = $"head_code.{k}.parametrizations.weight.";
            parts[k] = (tensors[p + "original0"], tensors[p + "original1"]);
            if (parts[k].Direction.Shape[0] != codes || parts[k].Direction.Shape[1] != hidden)
            {
                throw new InvalidDataException($"MiniCPM-o TTS: tts.{p}original1 is not [{codes}, {hidden}].");
            }
        }

        return WeightInfo.Derived(name, DataType.F32, new Shape((long)vq * codes, hidden), () =>
        {
            var all = new float[(long)vq * codes * hidden];
            for (int k = 0; k < vq; k++)
            {
                var g = WeightValues.ReadFloats(parts[k].Gain.ToWeightInfo());
                var v = WeightValues.ReadFloats(parts[k].Direction.ToWeightInfo());
                for (int r = 0; r < codes; r++)
                {
                    double norm = 0;
                    for (int i = 0; i < hidden; i++)
                    {
                        norm += (double)v[(r * hidden) + i] * v[(r * hidden) + i];
                    }

                    float scale = (float)(g[r] / Math.Sqrt(norm));
                    long row = ((long)k * codes) + r;
                    for (int i = 0; i < hidden; i++)
                    {
                        all[(row * hidden) + i] = v[(r * hidden) + i] * scale;
                    }
                }
            }

            return WeightValues.ToBytes(all);
        });
    }

    private static int Int(JsonElement e, string key, int fallback) => e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : fallback;

    private static float Float(JsonElement e, string key, float fallback) => e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetSingle() : fallback;

    private static bool Bool(JsonElement e, string key, bool fallback)
        => e.TryGetProperty(key, out var v) && v.ValueKind is JsonValueKind.True or JsonValueKind.False ? v.GetBoolean() : fallback;

    // The folder's files, or null when the path is no MiniCPM-o 2.6 TTS folder.
    private static Layout? Locate(string path)
    {
        string? folder = Directory.Exists(path) ? path : File.Exists(path) && path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) ? Path.GetDirectoryName(Path.GetFullPath(path)) : null;
        if (folder is null || !File.Exists(Path.Combine(folder, "config.json")))
        {
            return null;
        }

        string vocos = File.Exists(Path.Combine(folder, "assets", "Vocos.pt")) ? Path.Combine(folder, "assets", "Vocos.pt") : Path.Combine(folder, "Vocos.pt");
        string tokenizer = Path.Combine(folder, "assets", "chattts_tokenizer", "tokenizer.json");
        if (!File.Exists(vocos) || !File.Exists(tokenizer))
        {
            return null;
        }

        using (var config = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "config.json"))))
        {
            if (!config.RootElement.TryGetProperty("tts_config", out var tts) || tts.ValueKind != JsonValueKind.Object
                || !tts.TryGetProperty("model_type", out var type) || type.GetString() != "conditional_chattts")
            {
                return null;
            }
        }

        var files = Directory.GetFiles(folder, "*.safetensors").Order(StringComparer.Ordinal).ToArray();
        if (files.Length == 0)
        {
            return null;
        }

        bool tts0 = false;
        foreach (string file in files)
        {
            using var opened = SafetensorsFile.Open(file);
            foreach (string name in opened.Tensors.Keys)
            {
                if (name.StartsWith("llm.", StringComparison.Ordinal))
                {
                    return null;   // the whole checkpoint: the chat model's
                }

                tts0 |= name.StartsWith(Source, StringComparison.Ordinal);
            }
        }

        return tts0 ? new Layout(folder, files, vocos, tokenizer) : null;
    }

    private sealed record Layout(string Folder, string[] Files, string Vocos, string Tokenizer);
}
