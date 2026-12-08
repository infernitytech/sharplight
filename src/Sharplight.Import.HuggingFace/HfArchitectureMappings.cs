using System.Collections.Frozen;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The built-in <see cref="IHfArchitectureMapping"/>s keyed by HF <c>model_type</c> (case-insensitive): an immutable table built once, not a
/// registry. Mappings are part of the importer (internal); new model formats plug in as <c>IModelImporter</c>s through DI
/// (<c>services.AddModelImporter&lt;T&gt;()</c>).
/// </summary>
internal static class HfArchitectureMappings
{
    private static readonly FrozenDictionary<string, IHfArchitectureMapping> s_byModelType = Build();

    /// <summary>The built-in mappings keyed by each of their <see cref="IHfArchitectureMapping.ModelTypes"/>; later entries win.</summary>
    private static FrozenDictionary<string, IHfArchitectureMapping> Build()
    {
        var table = new Dictionary<string, IHfArchitectureMapping>(StringComparer.OrdinalIgnoreCase);
        Register(table, new Qwen35HfMapping());
        Register(table, new Qwen3VlHfMapping());
        Register(table, new Qwen2VlHfMapping());
        Register(table, new Qwen25OmniHfMapping());
        Register(table, new PaddleOcrVlHfMapping());
        Register(table, new DeepseekOcrHfMapping());
        Register(table, new Glm4vHfMapping());
        Register(table, new Da3HfMapping());
        Register(table, new VggtHfMapping());
        Register(table, new RfDetrHfMapping());
        Register(table, new HunyuanVlHfMapping());
        Register(table, new CogVlmHfMapping());
        Register(table, new NemotronHHfMapping());
        Register(table, new GraniteHybridHfMapping());
        Register(table, new ZayaHfMapping());
        Register(table, new FalconH1HfMapping());
        Register(table, new InklingHfMapping());
        Register(table, new Inkling2HfMapping());
        Register(table, new Mamba2HfMapping());
        Register(table, new Lfm2HfMapping());
        Register(table, new Lfm2VlHfMapping());
        Register(table, new MiniCpmV46HfMapping());
        Register(table, new MiniCpmVResamplerHfMapping());
        Register(table, new Lfm3VlHfMapping());
        Register(table, new InternVlHfMapping());
        Register(table, new GotOcr2HfMapping());
        Register(table, new KimiVlHfMapping());
        Register(table, new MiniMaxHfMapping());
        Register(table, new MambaHfMapping());
        Register(table, new LatentDecoderHfMapping());
        Register(table, new DeepseekV4HfMapping());
        Register(table, new Eagle3HfMapping());
        Register(table, new DflashHfMapping());
        Register(table, new MistralDsparkHfMapping());
        Register(table, new Gemma4AssistantHfMapping());
        Register(table, new PaliGemmaHfMapping());
        Register(table, new OpenVlaHfMapping());
        Register(table, new Pi0HfMapping());
        Register(table, new Pi0FastHfMapping());
        Register(table, new PrismaticVlaHfMapping());
        Register(table, new VisualRetrievalHfMapping());
        Register(table, new ColModernVBertHfMapping());
        Register(table, new LlavaPixtralHfMapping());
        Register(table, new LlavaOneVision2HfMapping());
        Register(table, new DecoderHfMapping());
        Register(table, new EncoderHfMapping());
        Register(table, new DebertaV2HfMapping());
        Register(table, new VitHfMapping());
        Register(table, new ClipHfMapping());
        Register(table, new TimmResNetHfMapping());
        Register(table, new ResNetHfMapping());
        Register(table, new ConvNextHfMapping());
        Register(table, new DinatHfMapping());
        Register(table, new MbConvHfMapping());
        Register(table, new DetrHfMapping());
        Register(table, new RtDetrHfMapping());
        Register(table, new PpDocLayoutHfMapping());
        Register(table, new PpOcrDetHfMapping());
        Register(table, new PpOcrRecHfMapping());
        Register(table, new PpLcNetHfMapping());
        Register(table, new YolosHfMapping());
        Register(table, new DepthAnythingHfMapping());
        Register(table, new DptHfMapping());
        Register(table, new SegformerHfMapping());
        Register(table, new Mask2FormerHfMapping());
        Register(table, new OneFormerHfMapping());
        Register(table, new BiRefNetHfMapping());
        Register(table, new EncodecHfMapping());
        Register(table, new ClapHfMapping());
        Register(table, new MusicGenHfMapping());
        Register(table, new DemucsHfMapping());
        Register(table, new ChronosBoltHfMapping());
        Register(table, new Chronos2HfMapping());
        Register(table, new ChronosHfMapping());
        Register(table, new CaduceusHfMapping());
        Register(table, new StripedHyenaHfMapping());
        Register(table, new TimesFmHfMapping());
        Register(table, new TimesFm25HfMapping());
        Register(table, new MoiraiHfMapping());
        Register(table, new Moirai2HfMapping());
        Register(table, new MoiraiMoeHfMapping());
        Register(table, new DacHfMapping());
        Register(table, new MimiHfMapping());
        Register(table, new Qwen3TtsTokenizerHfMapping());
        Register(table, new HiggsAudioTokenizerHfMapping());
        Register(table, new OmniVoiceHfMapping());
        Register(table, new Qwen3TtsHfMapping());
        Register(table, new CsmHfMapping());
        Register(table, new DiaHfMapping());
        Register(table, new VibeVoiceHfMapping());
        Register(table, new VibeVoiceAsrHfMapping());
        Register(table, new Sam2HfMapping());
        Register(table, new TrOcrHfMapping());
        Register(table, new Florence2HfMapping());
        Register(table, new T5HfMapping());
        Register(table, new BartHfMapping());
        Register(table, new WhisperHfMapping());
        Register(table, new MoonshineHfMapping());
        Register(table, new ParakeetHfMapping());
        Register(table, new GigaAmHfMapping());
        Register(table, new Wav2Vec2HfMapping());
        Register(table, new CanaryHfMapping());
        Register(table, new CohereAsrHfMapping());
        Register(table, new Qwen3AsrHfMapping());
        Register(table, new VoxtralHfMapping());
        Register(table, new VoxtralRealtimeHfMapping());
        Register(table, new NemotronAsrHfMapping());
        foreach (var family in DecoderFamilies())
        {
            Register(table, family);
        }

        return table.ToFrozenDictionary(StringComparer.OrdinalIgnoreCase);
    }

    /// <summary>The decoder-only families that map onto the canonical decoder through <see cref="HfDecoderFamilyMapping"/>.</summary>
    private static IEnumerable<IHfArchitectureMapping> DecoderFamilies()
    {
        yield return new MixtralHfMapping();
        yield return new AfmoeHfMapping();
        yield return new PhimoeHfMapping();
        yield return new Kolibri1HfMapping();
        yield return new MiMoV2FlashHfMapping();
        yield return new LagunaHfMapping();
        yield return new BloomHfMapping();
        yield return new MptHfMapping();
        yield return new SmolLm3HfMapping();
        yield return new Olmo2HfMapping();
        yield return new DomynEdgeHfMapping();
        yield return new ChameleonHfMapping();
        yield return new EmbeddingGemma2HfMapping();
        yield return new Glm4HfMapping();
        yield return new Ernie45HfMapping();
        yield return new HunyuanDenseHfMapping();
        yield return new Glm4MoeHfMapping();
        yield return new Ernie45MoeHfMapping();
        yield return new HunyuanMoeHfMapping();
        yield return new MiniMaxM2HfMapping();
        yield return new MiniMaxM3HfMapping();
        yield return new BailingMoeV2HfMapping();
        yield return new GptOssHfMapping();
        yield return new Llama4HfMapping();
        yield return new Dots1HfMapping();
        yield return new Qwen2MoeHfMapping();
        yield return new Jais2HfMapping();
        yield return new GraniteSwaHfMapping();
        yield return new MellumHfMapping();
        yield return new DbrxHfMapping();
        yield return new Cohere2MoeHfMapping();
        yield return new HyV3HfMapping();
        yield return new ExaoneMoeHfMapping();
        yield return new BitnetHfMapping();
        yield return new Ministral3HfMapping();
        yield return new ExaoneHfMapping();
        yield return new Exaone4HfMapping();
        yield return new SeedOssHfMapping();
        yield return new InternLm2HfMapping();
        yield return new GraniteHfMapping();
        yield return new MiniCpmHfMapping();
        yield return new PhiHfMapping();
        yield return new Starcoder2HfMapping();
        yield return new CohereHfMapping();
        yield return new FalconHfMapping();
        yield return new GptNeoXHfMapping();
        yield return new GptJHfMapping();
        yield return new Gpt2HfMapping();
        yield return new OptHfMapping();
        yield return new OlmoHfMapping();
        yield return new NemotronDenseHfMapping();
        yield return new StableLmHfMapping();
        yield return new ApertusHfMapping();
        yield return new ArceeHfMapping();
        yield return new Gemma1HfMapping();
        yield return new EuroBertHfMapping();
        yield return new DreamHfMapping();
        yield return new LladaHfMapping();
        yield return new ModernBertHfMapping();
        yield return new EsmHfMapping();
        yield return new EsmcHfMapping();
        yield return new HrmTextHfMapping();
        yield return new SenseNovaU1HfMapping();
        yield return new LimiteHfMapping();
        yield return new GroveMoeHfMapping();
        yield return new K2HorizonHfMapping();
        yield return new GraniteSwitchHfMapping();
        yield return new Spark25HfMapping();
        yield return new AionInstructHfMapping();
    }

    private static void Register(Dictionary<string, IHfArchitectureMapping> table, IHfArchitectureMapping mapping)
    {
        foreach (var modelType in mapping.ModelTypes)
        {
            table[modelType] = mapping;
        }
    }

    /// <summary>Every built-in mapping once.</summary>
    public static IEnumerable<IHfArchitectureMapping> All => s_byModelType.Values.Distinct();

    /// <summary>The mapping for a <c>model_type</c>, or null.</summary>
    public static IHfArchitectureMapping? Find(string? modelType)
        => modelType != null && s_byModelType.TryGetValue(modelType, out var m) ? m : null;

    /// <summary>
    /// The mapping of a checkpoint: by its <c>model_type</c>, except for checkpoints whose model type names their backbone rather than what
    /// they are (<c>qwen3_vl</c> visual retrievers, <see cref="VisualRetrievalHfMapping.IsQwen3VlRetriever"/>).
    /// </summary>
    /// <param name="config">The checkpoint's config (its directory is read for sentence-transformers modules).</param>
    public static IHfArchitectureMapping? Find(HfConfig config)
        => VisualRetrievalHfMapping.IsQwen3VlRetriever(config) ? Find("colpali") : Find(config.ModelType);
}
