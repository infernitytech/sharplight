using System.Text.Json;
using Sharplight.Llm;
using Sharplight.Models;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// #1407: <c>generation_config.json</c>'s sampling fields become the canonical <c>general.sampling.*</c> keys (llama.cpp's GGUF names), which
/// <see cref="SamplingDefaults.FromMetadata"/> reads back as the model's recommended sampling.
/// </summary>
public class GenerationConfigSamplingTests
{
    private static Dictionary<string, object> Read(string json)
    {
        var md = new Dictionary<string, object>(StringComparer.Ordinal);
        using var doc = JsonDocument.Parse(json);
        HfGenerationConfig.AddSampling(md, doc.RootElement);
        return md;
    }

    [Fact]
    public void Qwen3GenerationConfig_BecomesTheRecommendedSampling()
    {
        // Qwen3-4B's generation_config.json.
        var md = Read("""{"bos_token_id":151643,"do_sample":true,"eos_token_id":[151645,151643],"pad_token_id":151643,"temperature":0.6,"top_k":20,"top_p":0.95}""");
        Assert.Equal(20, md[CanonicalKeys.SamplingTopK]);
        Assert.Equal(0.6f, md[CanonicalKeys.SamplingTemperature]);
        Assert.False(md.ContainsKey(CanonicalKeys.SamplingMinP));

        var recommended = SamplingDefaults.FromMetadata(md);
        Assert.Equal(new SamplingDefaults { Temperature = 0.6f, TopK = 20, TopP = 0.95f }, recommended);
        var sampling = recommended!.Over(SamplingDefaults.Fallback);
        Assert.Equal((0.6f, 20, 0.95f, 0.05f), (sampling.Temperature, sampling.TopK, sampling.TopP, sampling.MinP));
    }

    [Fact]
    public void GreedyOrEmptyConfigs_RecommendNothing()
    {
        Assert.Empty(Read("""{"do_sample":false,"temperature":0.6,"top_p":0.9}"""));
        Assert.Null(SamplingDefaults.FromMetadata(Read("""{"bos_token_id":1,"eos_token_id":2}""")));
    }

    [Fact]
    public void GgufStyleValues_AndOutOfRangeValues()
    {
        // GGUF files store top_k as an unsigned integer; a top_p above 1 or a negative temperature is no advice.
        var md = new Dictionary<string, object>
        {
            [CanonicalKeys.SamplingTopK] = 64u, [CanonicalKeys.SamplingTopP] = 1.5f, [CanonicalKeys.SamplingTemperature] = -1f,
            [CanonicalKeys.SamplingMinP] = 0.01, [CanonicalKeys.SamplingRepetitionPenalty] = "1.1",
        };
        Assert.Equal(new SamplingDefaults { TopK = 64, MinP = 0.01f }, SamplingDefaults.FromMetadata(md));
    }
}
