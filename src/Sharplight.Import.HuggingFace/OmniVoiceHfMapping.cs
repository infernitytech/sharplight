using System.Text.Json.Nodes;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// OmniVoice (<c>omnivoice</c>, k2-fsa: a Qwen3 backbone over text tokens and eight audio codebooks, decoded by masked diffusion) → canonical <c>omnivoice</c> (documented on
/// <c>OmniVoiceAdapter</c>). The backbone (<c>llm.</c>) maps through <see cref="DecoderHfMapping"/> as a bidirectional model whose rows are embedded by the host (<c>decoder.embedding_input</c>),
/// with the eight audio heads as the output projection (<c>lm_head</c>, 8 × 1025 rows) and the text embedding kept as the token embedding; the audio embedding table keeps its name under
/// <c>omnivoice.</c>. The audio tokenizer in <c>audio_tokenizer/</c> is the model's vocoder companion (<see cref="HiggsAudioTokenizerHfMapping"/>).
/// </summary>
internal sealed class OmniVoiceHfMapping : IHfArchitectureMapping
{
    /// <summary>The folder of the audio tokenizer inside the model folder.</summary>
    public const string AudioTokenizerFolder = "audio_tokenizer";

    private const string Llm = "llm.";

    /// <inheritdoc/>
    public string Architecture => "omnivoice";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["omnivoice"];

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        var md = new Dictionary<string, object>(StringComparer.Ordinal);
        using (var config = LlmConfig(c))
        {
            foreach (var (key, value) in new DecoderHfMapping().MapHyperParameters(config, options))
            {
                md[key] = value;
            }
        }

        DreamHfMapping.AddDiffusion(md, c, shiftLogits: false);
        string a = Architecture + ".";
        int codebooks = c.Int("num_audio_codebook");
        md[a + "codebooks"] = codebooks;
        md[a + "audio_vocab"] = c.Int("audio_vocab_size");
        md[a + "mask_id"] = c.Int("audio_mask_id");
        md[a + "codebook_weights"] = c.Root.GetProperty("audio_codebook_weights").EnumerateArray().Select(v => (float)v.GetDouble()).ToArray();
        return md;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var collector = new HfWeightCollector();
        var llm = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        foreach (var (name, tensor) in tensors)
        {
            if (name.StartsWith(Llm, StringComparison.Ordinal))
            {
                llm["model." + name[Llm.Length..]] = tensor;
            }
            else if (name == "audio_heads.weight")
            {
                llm["lm_head.weight"] = tensor;
            }
            else if (name == "audio_embeddings.weight")
            {
                collector.Add(WeightTransforms.Plain(tensor.ToWeightInfo(), Architecture + ".audio_embedding.weight"));
            }
            else if (name != "codebook_layer_offsets")
            {
                collector.AddUnmapped(name);
            }
        }

        using (var config = LlmConfig(c))
        {
            foreach (var (_, w) in new DecoderHfMapping().MapWeights(config, llm, options))
            {
                collector.Add(w);
            }
        }

        collector.ThrowIfUnmapped(c.ModelType);
        return collector.Weights;
    }

    /// <inheritdoc/>
    public void AddMetadata(IDictionary<string, object> metadata, HfConfig config, string directory) => metadata["decoder.embedding_input"] = true;

    /// <summary>
    /// The audio tokenizer folder as the vocoder companion. A fine-tune that ships only the language model (tokenaii/Replica-Harf-EG / -SA, #194) uses the base model's
    /// tokenizer, as the omnivoice package does: then the tokenizer is taken from the Hugging Face cache when it holds <see cref="BaseRepository"/>'s
    /// <c>audio_tokenizer/</c> (the pinned <see cref="BaseRevision"/> first) or <see cref="CodecRepository"/> (the same files, which the package downloads).
    /// </summary>
    /// <param name="directory">The model folder.</param>
    public IReadOnlyDictionary<string, string> FindCompanions(string directory) => FindCompanions(directory, HubCacheDirectories());

    /// <summary>The Hub repository of the base model whose <c>audio_tokenizer/</c> fine-tunes without one use.</summary>
    public const string BaseRepository = "k2-fsa/OmniVoice";

    /// <summary>The pinned revision of <see cref="BaseRepository"/> (the verified catalog entry's).</summary>
    public const string BaseRevision = "c5fdb5ccb189668d56333f77ba2629f4cd7535f4";

    /// <summary>The repository the omnivoice package loads the tokenizer from when a model has no <c>audio_tokenizer/</c> (identical files).</summary>
    public const string CodecRepository = "eustlb/higgs-audio-v2-tokenizer";

    /// <summary><see cref="FindCompanions(string)"/> with the Hugging Face cache folders to look in.</summary>
    /// <param name="directory">The model folder.</param>
    /// <param name="hubCaches">Hugging Face hub cache folders (<c>models--owner--name/snapshots/revision</c> inside).</param>
    internal static IReadOnlyDictionary<string, string> FindCompanions(string directory, IEnumerable<string> hubCaches)
    {
        string codec = Path.Combine(directory, AudioTokenizerFolder);
        if (File.Exists(Path.Combine(codec, "config.json")))
        {
            return new Dictionary<string, string> { [AuxiliaryRoles.Vocoder] = codec };
        }

        foreach (string cache in hubCaches)
        {
            foreach (var (repository, folder) in new[] { (BaseRepository, AudioTokenizerFolder), (CodecRepository, "") })
            {
                string snapshots = Path.Combine(cache, "models--" + repository.Replace("/", "--", StringComparison.Ordinal), "snapshots");
                if (!Directory.Exists(snapshots))
                {
                    continue;
                }

                var revisions = Directory.GetDirectories(snapshots).OrderByDescending(d => Path.GetFileName(d) == BaseRevision).ThenBy(d => d, StringComparer.Ordinal);
                foreach (string revision in revisions)
                {
                    string candidate = Path.Combine(revision, folder);
                    if (IsCodec(candidate))
                    {
                        return new Dictionary<string, string> { [AuxiliaryRoles.Vocoder] = Path.GetFullPath(candidate) };
                    }
                }
            }
        }

        return new Dictionary<string, string>();
    }

    // The hub cache folders in huggingface_hub's order: HF_HUB_CACHE, HF_HOME/hub, XDG_CACHE_HOME/huggingface/hub, ~/.cache/huggingface/hub.
    internal static IEnumerable<string> HubCacheDirectories()
    {
        if (Environment.GetEnvironmentVariable("HF_HUB_CACHE") is { Length: > 0 } hub)
        {
            yield return hub;
            yield break;
        }

        if (Environment.GetEnvironmentVariable("HF_HOME") is { Length: > 0 } home)
        {
            yield return Path.Combine(home, "hub");
            yield break;
        }

        string cache = Environment.GetEnvironmentVariable("XDG_CACHE_HOME") is { Length: > 0 } xdg
            ? xdg
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache");
        yield return Path.Combine(cache, "huggingface", "hub");
    }

    private static bool IsCodec(string folder) => File.Exists(Path.Combine(folder, "config.json")) && File.Exists(Path.Combine(folder, "model.safetensors"));

    // A Qwen3 causal-LM configuration of the backbone (the head is the audio heads').
    private static HfConfig LlmConfig(HfConfig c)
    {
        var node = JsonNode.Parse(c.Root.GetProperty("llm_config").GetRawText())!.AsObject();
        node["model_type"] = "qwen3";
        node["architectures"] = new JsonArray("Qwen3ForCausalLM");
        node["tie_word_embeddings"] = false;
        return HfConfig.Parse(node.ToJsonString(), c.Directory);
    }
}
