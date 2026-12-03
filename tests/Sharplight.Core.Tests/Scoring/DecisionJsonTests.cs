using System.Text.Json.Nodes;
using Xunit;
using Sharplight.Scoring;

namespace Sharplight.Core.Tests.Scoring;

/// <summary>
/// <see cref="DecisionJson"/> writes JSON as Python's <c>json.dumps(sort_keys=True, separators=(',', ':'), ensure_ascii=False)</c> (the decision
/// models' reference encoders) and llama.cpp's <c>tojson</c> do; the expected texts are Python's output.
/// </summary>
public class DecisionJsonTests
{
    [Theory]
    [InlineData(1.0, "1.0")]
    [InlineData(38.4, "38.4")]
    [InlineData(-2.5, "-2.5")]
    [InlineData(0.1 + 0.2, "0.30000000000000004")]
    [InlineData(0.0001, "0.0001")]
    [InlineData(0.00001, "1e-05")]
    [InlineData(1e16, "1e+16")]
    [InlineData(1234567890123456.0, "1234567890123456.0")]
    [InlineData(123456789012345680.0, "1.2345678901234568e+17")]
    [InlineData(1.5e300, "1.5e+300")]
    [InlineData(5e-324, "5e-324")]
    [InlineData(0.0, "0.0")]
    public void FloatsAreWrittenAsPythonRepr(double value, string expected)
        => Assert.Equal(expected, DecisionJson.Float(value));

    [Fact]
    public void ObjectsAreCompactWithSortedKeysAndRawUnicode()
    {
        var value = JsonNode.Parse("""{"b": [1, 2.50, true, null], "a": {"z": "Grüße \"x\"\n\t\u0001", "é": 1e2, "Z": -0}, "😀": 0, "�": 1}""");
        Assert.Equal("{\"a\":{\"Z\":0,\"z\":\"Grüße \\\"x\\\"\\n\\t\\u0001\",\"é\":100.0},\"b\":[1,2.5,true,null],\"�\":1,\"😀\":0}", DecisionJson.Write(value));
    }

    [Fact]
    public void TextStaysTextAndOtherValuesBecomeJson()
    {
        Assert.Equal("plain \"text\"", DecisionJson.Text(JsonValue.Create("plain \"text\"")));
        Assert.Equal("[\"a\",1]", DecisionJson.Text(JsonNode.Parse("[\"a\", 1]")));
        Assert.Equal("{\"temperature_c\":38.4}", DecisionJson.Text(new JsonObject { ["temperature_c"] = 38.4 }));
    }
}
