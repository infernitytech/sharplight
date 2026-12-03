using Xunit;
using Sharplight.Scoring;

namespace Sharplight.Core.Tests.Scoring;

/// <summary>
/// <see cref="DecisionCalibration"/> in <see cref="DecisionPrompts.Answer"/> as llama.cpp's <c>server-decision.cpp</c> applies it: the score bias of
/// the level count first, then the temperature of the question ("&lt;kind&gt;.&lt;bucket&gt;", else "&lt;kind&gt;", else 1).
/// </summary>
public class DecisionCalibrationTests
{
    private static double[] Softmax(IEnumerable<double> logits)
    {
        var l = logits.ToArray();
        double max = l.Max();
        double sum = l.Sum(x => Math.Exp(x - max));
        return [.. l.Select(x => Math.Exp(x - max) / sum)];
    }

    [Fact]
    public void Score_answers_add_the_bias_of_their_level_count_then_divide_by_the_temperature()
    {
        float[] bias = [0.04f, 0.2f, 0.08f, -0.15f, -0.17f];
        var calibration = new DecisionCalibration(
            new Dictionary<string, float> { ["score"] = 2f, ["score.3_5"] = 0.5f },
            new Dictionary<int, IReadOnlyList<float>> { [5] = bias, [3] = [9f, 9f, 9f] });
        var q = DecisionQuestion.Score("s", "Rate it.", "a", "b", "c", "d", "e");
        float[] scores = [0.3f, -1.2f, 0.7f, 0.1f, 1.5f];
        var answer = DecisionPrompts.Answer(DecisionPromptFormat.VllmDecision2, q, q.Criteria, scores, calibration);
        var expected = Softmax(scores.Select((s, i) => ((double)s + bias[i]) / 0.5));
        Assert.Equal(expected, answer.Probabilities.Select(p => p.Value), (a, b) => Math.Abs(a - b) < 1e-12);
        Assert.Equal(expected.Select((p, i) => p * i).Sum(), answer.Score!.Value, 1e-12);
    }

    [Fact]
    public void Choices_use_the_bucket_of_their_option_count_and_get_no_score_bias()
    {
        var calibration = new DecisionCalibration(
            new Dictionary<string, float> { ["choice"] = 3f, ["choice.2"] = 0.25f },
            new Dictionary<int, IReadOnlyList<float>> { [3] = [5f, 0f, 0f] });
        var three = DecisionQuestion.Choice("c", "Pick.", new DecisionOption("x"), new DecisionOption("y"), new DecisionOption("z"));
        float[] scores = [0.5f, 1f, -0.5f];
        var answer = DecisionPrompts.Answer(DecisionPromptFormat.Clef, three, three.Criteria, scores, calibration);
        Assert.Equal(Softmax(scores.Select(s => s / 3.0)), answer.Probabilities.Select(p => p.Value), (a, b) => Math.Abs(a - b) < 1e-12);
        Assert.Equal("y", answer.Choice);

        Assert.Equal(0.25f, calibration.Temperature(QuestionKind.Choice, 2));
        Assert.Equal(3f, calibration.Temperature(QuestionKind.Choice, 11));
        Assert.Equal(1f, calibration.Temperature(QuestionKind.Binary, 2));
    }

    [Theory]
    [InlineData(2, "2")]
    [InlineData(3, "3_5")]
    [InlineData(5, "3_5")]
    [InlineData(6, "6_10")]
    [InlineData(10, "6_10")]
    [InlineData(11, "11")]
    [InlineData(200, "11")]
    public void Temperature_buckets_follow_llama_cpp(int options, string bucket)
    {
        var calibration = new DecisionCalibration(new Dictionary<string, float> { ["noul." + bucket] = 0.7f }, new Dictionary<int, IReadOnlyList<float>>());
        Assert.Equal(0.7f, calibration.Temperature(QuestionKind.Binary, options));
    }

    [Fact]
    public void Media_requests_take_the_image_temperature()
    {
        var calibration = new DecisionCalibration(new Dictionary<string, float> { ["choice"] = 2f, ["image"] = 4f }, new Dictionary<int, IReadOnlyList<float>>());
        Assert.Equal(4f, calibration.Temperature(QuestionKind.Choice, 3, hasMedia: true));
        Assert.Equal(2f, calibration.Temperature(QuestionKind.Choice, 3));
    }

    [Fact]
    public void Without_calibration_the_answer_is_the_plain_softmax()
    {
        var q = DecisionQuestion.Score("s", "Rate it.", "a", "b", "c");
        float[] scores = [0.3f, -1.2f, 0.7f];
        var plain = DecisionPrompts.Answer(DecisionPromptFormat.Clef, q, q.Criteria, scores);
        var none = DecisionPrompts.Answer(DecisionPromptFormat.Clef, q, q.Criteria, scores, DecisionCalibration.None);
        Assert.Equal(Softmax(scores.Select(s => (double)s)), plain.Probabilities.Select(p => p.Value), (a, b) => Math.Abs(a - b) < 1e-12);
        Assert.Equal(plain.Probabilities, none.Probabilities);
    }

    [Fact]
    public void Properties_round_trip()
    {
        var properties = new Dictionary<string, object>
        {
            ["span_head_type"] = "endpoint",
            [DecisionCalibration.TemperatureProperty + "choice.3_5"] = 1.5f,
            [DecisionCalibration.ScoreBiasProperty + "5"] = new[] { 0.04f, 0.2f, 0.08f, -0.15f, -0.17f },
        };
        var calibration = DecisionCalibration.FromProperties(properties);
        Assert.Equal(1.5f, calibration.Temperature(QuestionKind.Choice, 4));
        Assert.Equal([0.04f, 0.2f, 0.08f, -0.15f, -0.17f], calibration.ScoreBias(5));
        Assert.Null(calibration.ScoreBias(4));
        Assert.Same(DecisionCalibration.None, DecisionCalibration.FromProperties(new Dictionary<string, object> { ["span_head_type"] = "endpoint" }));
    }

    [Fact]
    public void Invalid_calibrations_are_rejected()
    {
        var noBias = new Dictionary<int, IReadOnlyList<float>>();
        Assert.Throws<ArgumentException>(() => new DecisionCalibration(new Dictionary<string, float> { ["choice"] = 0f }, noBias));
        Assert.Throws<ArgumentException>(() => new DecisionCalibration(new Dictionary<string, float> { ["choice"] = -1f }, noBias));
        Assert.Throws<ArgumentException>(() => new DecisionCalibration(new Dictionary<string, float>(), new Dictionary<int, IReadOnlyList<float>> { [3] = [1f, 2f] }));
        Assert.Throws<ArgumentException>(() => new DecisionCalibration(new Dictionary<string, float>(), new Dictionary<int, IReadOnlyList<float>> { [1] = [1f] }));
    }
}
