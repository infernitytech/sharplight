using Sharplight.Models;
using Xunit;

namespace Sharplight.Import.Gguf.Tests;

/// <summary>
/// The answer calibration of llama.cpp decision GGUFs (<see cref="DecisionGgufCalibration"/>): <c>decision.temperature.*</c> and
/// <c>decision.score_bias.&lt;n&gt;.&lt;level&gt;</c> become the canonical <c>span_head.temperature.*</c> / <c>span_head.score_bias.&lt;n&gt;</c>.
/// </summary>
public class DecisionGgufCalibrationTests
{
    [Fact]
    public void Temperatures_and_score_biases_become_canonical_keys()
    {
        var metadata = new Dictionary<string, object>
        {
            ["vllm-decision2.decision.type"] = "vllm-decision2",
            ["vllm-decision2.decision.temperature.choice"] = 1.5f,
            ["vllm-decision2.decision.temperature.score.3_5"] = 0.8f,
            ["vllm-decision2.decision.score_bias.5.1"] = 0.2f,
            ["vllm-decision2.decision.score_bias.5.0"] = 0.04f,
            ["vllm-decision2.decision.score_bias.5.4"] = -0.17f,
            ["vllm-decision2.decision.score_bias.3.2"] = 1f,
        };
        var md = new Dictionary<string, object>();
        DecisionGgufCalibration.Add(md, new GgufMetadataView(metadata, "vllm-decision2"));
        Assert.Equal(1.5f, md[CanonicalKeys.SpanHeadTemperaturePrefix + "choice"]);
        Assert.Equal(0.8f, md[CanonicalKeys.SpanHeadTemperaturePrefix + "score.3_5"]);
        // Levels without a key are 0, as in llama.cpp.
        Assert.Equal(new[] { 0.04f, 0.2f, 0f, 0f, -0.17f }, md[CanonicalKeys.SpanHeadScoreBiasPrefix + "5"]);
        Assert.Equal(new[] { 0f, 0f, 1f }, md[CanonicalKeys.SpanHeadScoreBiasPrefix + "3"]);
        Assert.Equal(4, md.Count);
    }

    [Theory]
    [InlineData("clef.decision.temperature.choice", 0f)]
    [InlineData("clef.decision.temperature.choice", -2f)]
    [InlineData("clef.decision.score_bias.5.5", 1f)]
    [InlineData("clef.decision.score_bias.1.0", 1f)]
    [InlineData("clef.decision.score_bias.256.0", 1f)]
    [InlineData("clef.decision.score_bias.5", 1f)]
    public void Invalid_keys_are_rejected(string key, float value)
    {
        var md = new Dictionary<string, object>();
        Assert.Throws<InvalidDataException>(() => DecisionGgufCalibration.Add(md, new GgufMetadataView(new Dictionary<string, object> { [key] = value }, "clef")));
    }
}
