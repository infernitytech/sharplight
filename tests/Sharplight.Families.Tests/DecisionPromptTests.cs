using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Cpu;
using Sharplight.Runtime;
using Sharplight.Scoring;
using Sharplight.Tasks;

namespace Sharplight.Families.Tests;

/// <summary>
/// Typed decisions (<see cref="DecisionPrompts"/>, <see cref="SpanScorerDecisions.DecideAsync"/>) on the tiny decision models (CPU): the records of
/// their generators (<c>tests/Sharplight.Families.Tests/tools/mk_tiny_clef.py</c>, <c>mk_tiny_vllm_decision2.py</c>), given as typed questions,
/// render to the reference token ids of <c>reference_scores.json</c>, and the answers carry the softmax of the reference scores.
/// </summary>
public class DecisionPromptTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");

    private static JsonObject Ticket() => new() { ["ticket"] = "The app crashes when I open the camera.", ["plan"] = "pro" };

    private static DecisionOption[] Teams() =>
    [
        new("mobile", "Mobile apps"), new("billing", "Payments and invoices"), new("infra", "Servers and networking"),
    ];

    /// <summary>The records of mk_tiny_clef.py: a choice and a yes/no question decided jointly; a 5-level score.</summary>
    private static DecisionRequest[] ClefRecords() =>
    [
        new(Ticket(), [
            DecisionQuestion.Choice("team", "Which team should handle the ticket?", Teams()),
            DecisionQuestion.Binary("urgent", "Does the ticket need an answer today?"),
        ]),
        new("The review says: decent food, slow service, nice view.", [
            DecisionQuestion.Score("sentiment", "Rate the overall sentiment.", "bad", "poor", "mixed", "good", "great"),
        ]),
    ];

    /// <summary>The rows of mk_tiny_vllm_decision2.py, one question each (the score row keys its levels "1" to "5", so it is built directly).</summary>
    private static DecisionRequest[] Decision2Records() =>
    [
        new(Ticket(), [DecisionQuestion.Choice("a", "Which team should handle the ticket?", Teams())]),
        new("The review says: decent food, slow service, nice view.", [
            new DecisionQuestion("b", QuestionKind.Score, "Rate the overall sentiment from 1 (bad) to 5 (great).",
                [.. Enumerable.Range(1, 5).Select(i => new DecisionOption($"{i}", $"level {i}"))]),
        ]),
        new(new JsonObject { ["temperature_c"] = 38.4 }, [
            DecisionQuestion.Binary("c", "Does the patient have a fever?", new DecisionOption("true", "Yes"), new DecisionOption("false", "No")),
        ]),
    ];

    [Theory]
    [InlineData("hf/tiny-random-clef", DecisionPromptFormat.Clef)]
    [InlineData("hf/tiny-random-vllm-decision2", DecisionPromptFormat.VllmDecision2)]
    public async Task Typed_questions_render_the_reference_prompts(string model, DecisionPromptFormat format)
    {
        string path = Path.Combine(Models, model);
        string refPath = Path.Combine(path, "reference_scores.json");
        Assert.SkipUnless(Directory.Exists(path) && File.Exists(refPath), $"{path} or {refPath} not present");
        var cpu = new CpuProvider();
        using var device = cpu.OpenDevice(cpu.GetDevices()[0]);
        var options = TaskLoadOptions.ForKind(Sharplight.Models.ModelKinds.SpanScoring);
        options.ModelPath = path;
        options.Devices = [new DeviceSlot { Device = device }];
        options.MaxBatchTokens = 512;
        using var loaded = TaskModel.Load(TestHost.Loader, options, TestContext.Current.CancellationToken);
        using var scorer = TestHost.Services.GetRequiredService<TaskClientProvider>().Create<ISpanScorer>(loaded);
        Assert.Equal(format, scorer.DecisionFormat);

        using var json = JsonDocument.Parse(File.ReadAllText(refPath));
        var references = json.RootElement.GetProperty("prompts").EnumerateArray().ToArray();
        var records = format == DecisionPromptFormat.Clef ? ClefRecords() : Decision2Records();
        Assert.Equal(references.Length, records.Length);
        for (int r = 0; r < records.Length; r++)
        {
            var prompts = DecisionPrompts.Render(format, records[r]);
            var prompt = Assert.Single(prompts);
            var tokens = ((SpanScorerClient)scorer).Encode(prompt.Segments).Tokens.ToArray();
            Assert.Equal(references[r].GetProperty("token_ids").EnumerateArray().Select(e => e.GetInt32()), tokens);

            // The answers are the softmax of the reference scores, question by question, in the model's option order.
            var expected = references[r].GetProperty("scores").EnumerateArray().Select(e => e.GetDouble()).ToArray();
            var result = await scorer.DecideAsync(records[r], cancellationToken: TestContext.Current.CancellationToken);
            Assert.Equal(tokens.Length, result.InputTokens);
            int first = 0;
            for (int q = 0; q < result.Answers.Count; q++)
            {
                var answer = result.Answers[q];
                Assert.Equal(records[r].Questions[q].Id, answer.Id);
                var own = expected.AsSpan(first, answer.Probabilities.Count).ToArray();
                first += own.Length;
                double max = own.Max();
                double sum = own.Sum(s => Math.Exp(s - max));
                for (int i = 0; i < own.Length; i++)
                {
                    Assert.Equal(Math.Exp(own[i] - max) / sum, answer.Probabilities[i].Value, 2e-3);
                }

                Assert.Equal(prompt.Options[q].Select(o => o.Key), answer.Probabilities.Select(p => p.Key));
            }

            Assert.Equal(expected.Length, first);
        }
    }
}
