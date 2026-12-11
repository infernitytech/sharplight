using System.Collections.Frozen;

namespace Sharplight.Import.Gguf;

/// <summary>
/// The built-in <see cref="IGgufArchitectureMapping"/>s keyed by GGUF architecture id (case-insensitive): an immutable table built once, not a
/// registry. Mappings are part of the importer (internal); new model formats plug in as <c>IModelImporter</c>s through DI
/// (<c>services.AddModelImporter&lt;T&gt;()</c>).
/// </summary>
internal static class GgufArchitectureMappings
{
    private static readonly FrozenDictionary<string, IGgufArchitectureMapping> s_byArch = Build();

    /// <summary>The built-in mappings keyed by each of their <see cref="IGgufArchitectureMapping.GgufArchitectures"/>; later entries win.</summary>
    private static FrozenDictionary<string, IGgufArchitectureMapping> Build()
    {
        var table = new Dictionary<string, IGgufArchitectureMapping>(StringComparer.OrdinalIgnoreCase);
        Register(table, new Qwen35GgufMapping());
        Register(table, new Qwen3VlGgufMapping());
        Register(table, new NemotronHGgufMapping());
        Register(table, new HybridGgufMapping());
        Register(table, new Zaya1GgufMapping());
        Register(table, new ZayaGgufMapping());
        Register(table, new Metis16GgufMapping());
        Register(table, new MiniMax01GgufMapping());
        Register(table, new InklingGgufMapping());
        Register(table, new Inkling2GgufMapping());
        Register(table, new Rwkv7GgufMapping());
        Register(table, new Rwkv6GgufMapping());
        Register(table, new LatentDecoderGgufMapping());
        Register(table, new DeepSeek4GgufMapping());
        Register(table, new Eagle3GgufMapping());
        Register(table, new WavTokenizerGgufMapping());
        Register(table, new WhisperGgufMapping());
        Register(table, new SileroVadGgufMapping());
        Register(table, new ParakeetGgufMapping());
        Register(table, new NemoAsrGgufMapping());
        Register(table, new Qwen3AsrGgufMapping());
        Register(table, new CanaryGgufMapping());
        Register(table, new PocketTtsGgufMapping());
        Register(table, new Qwen3TtsGgufMapping());
        Register(table, new DflashGgufMapping());
        Register(table, new Gemma4AssistantGgufMapping());
        Register(table, new ClipGgufMapping());
        Register(table, new DecoderGgufMapping());
        Register(table, new EncoderGgufMapping());
        Register(table, new T5GgufMapping());
        foreach (var family in DecoderFamilies())
        {
            Register(table, family);
        }

        return table.ToFrozenDictionary(StringComparer.OrdinalIgnoreCase);
    }

    /// <summary>The llama.cpp decoder-only families that map onto the canonical decoder through <see cref="GgufDecoderFamilyMapping"/>.</summary>
    private static IEnumerable<IGgufArchitectureMapping> DecoderFamilies()
    {
        yield return new SmolLm3GgufMapping();
        yield return new Olmo2GgufMapping();
        yield return new DomynEdgeGgufMapping();
        yield return new ChameleonGgufMapping();
        yield return new Glm4GgufMapping();
        yield return new Ernie45GgufMapping();
        yield return new HunyuanDenseGgufMapping();
        yield return new HunyuanVlGgufMapping();
        yield return new CogVlmGgufMapping();
        yield return new ExaoneGgufMapping();
        yield return new Exaone4GgufMapping();
        yield return new SeedOssGgufMapping();
        yield return new InternLm2GgufMapping();
        yield return new Qwen1GgufMapping();
        yield return new XverseGgufMapping();
        yield return new Gemma1GgufMapping();
        yield return new OpenElmGgufMapping();
        yield return new GraniteGgufMapping();
        yield return new MiniCpmGgufMapping();
        yield return new Phi2GgufMapping();
        yield return new Starcoder2GgufMapping();
        yield return new CommandRGgufMapping();
        yield return new FalconGgufMapping();
        yield return new GptNeoXGgufMapping();
        yield return new Gpt2GgufMapping();
        yield return new OlmoGgufMapping();
        yield return new NemotronGgufMapping();
        yield return new StableLmGgufMapping();
        yield return new ApertusGgufMapping();
        yield return new ArceeGgufMapping();
        yield return new Glm4MoeGgufMapping();
        yield return new Ernie45MoeGgufMapping();
        yield return new RoutedMoeGgufMapping();
        yield return new MiniMaxM3GgufMapping();
        yield return new Qwen2MoeGgufMapping();
        yield return new RefactGgufMapping();
        yield return new JaisGgufMapping();
        yield return new OrionGgufMapping();
        yield return new CodeShellGgufMapping();
        yield return new PlamoGgufMapping();
        yield return new Plamo3GgufMapping();
        yield return new PanguEmbeddedGgufMapping();
        yield return new MaincoderGgufMapping();
        yield return new Spark25GgufMapping();
        yield return new BaichuanGgufMapping();
        yield return new Jais2GgufMapping();
        yield return new GraniteSwaGgufMapping();
        yield return new MellumGgufMapping();
        yield return new DbrxGgufMapping();
        yield return new PhimoeGgufMapping();
        yield return new MaionCoderGgufMapping();
        yield return new BeamGgufMapping();
        yield return new MuseSparkGgufMapping();
        yield return new DeepseekGgufMapping();
        yield return new Deepseek2OcrGgufMapping();
        yield return new BailingMoeGgufMapping();
        yield return new Cohere2MoeGgufMapping();
        yield return new HunyuanMoeGgufMapping();
        yield return new ExaoneMoeGgufMapping();
        yield return new SmallThinkerGgufMapping();
        yield return new GptOssGgufMapping();
        yield return new Llama4GgufMapping();
        yield return new Mistral3GgufMapping();
        yield return new BitnetGgufMapping();
        yield return new AfmoeGgufMapping();
        yield return new Mimo2GgufMapping();
        yield return new LagunaGgufMapping();
        yield return new BloomGgufMapping();
        yield return new MptGgufMapping();
        yield return new TalkieGgufMapping();
        yield return new NanbeigeGgufMapping();
        yield return new ArcticGgufMapping();
        yield return new DeciGgufMapping();
        yield return new GrokGgufMapping();
        yield return new MapleGgufMapping();
        yield return new Step35GgufMapping();
        yield return new Kolibri1GgufMapping();
        yield return new RicursiveGgufMapping();
        yield return new EuroBertGgufMapping();
        yield return new DreamGgufMapping();
        yield return new LladaGgufMapping();
        yield return new NeoBertGgufMapping();
        yield return new LlamaEmbedGgufMapping();
        yield return new GemmaEmbeddingGgufMapping();
        yield return new ModernBertGgufMapping();
        yield return new HrmTextGgufMapping();
        yield return new SenseNovaU1GgufMapping();
        yield return new LimiteGgufMapping();
        yield return new GroveMoeGgufMapping();
        yield return new K2HorizonGgufMapping();
        yield return new VllmDecision2GgufMapping();
        yield return new GraniteSwitchGgufMapping();
    }

    private static void Register(Dictionary<string, IGgufArchitectureMapping> table, IGgufArchitectureMapping mapping)
    {
        foreach (var architecture in mapping.GgufArchitectures)
        {
            table[architecture] = mapping;
        }
    }

    /// <summary>Every built-in mapping once.</summary>
    public static IEnumerable<IGgufArchitectureMapping> All => s_byArch.Values.Distinct();

    /// <summary>The mapping for a <c>general.architecture</c> value, or null.</summary>
    public static IGgufArchitectureMapping? Find(string? ggufArchitecture)
        => ggufArchitecture != null && s_byArch.TryGetValue(ggufArchitecture, out var m) ? m : null;
}
