using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// The clients of a hosted task model (#876, #979): <c>slots</c> conversation clients for speech-to-speech, <c>slots</c> recognizers for speech recognition,
/// one for the other kinds; the file-size footprint counts activations and state once per client.
/// </summary>
public sealed class TaskModelClientCountTests
{
    private static HostedModelSettings Settings(ModelKind kind, string? task, int? slots, string path = "/m.slm")
        => HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = path, Kind = kind, Task = task, Slots = slots }, new HostedModelDefaults { Slots = 8 }, false);

    [Theory]
    [InlineData(ModelKind.Task, ModelKinds.SpeechRecognition, 3, 3)]
    [InlineData(ModelKind.Task, ModelKinds.SpeechRecognition, null, 1)]
    [InlineData(ModelKind.Task, ModelKinds.SpeechToSpeech, 2, 2)]
    [InlineData(ModelKind.Task, ModelKinds.SpeechSynthesis, 4, 1)]
    [InlineData(ModelKind.Task, ModelKinds.ImageGeneration, 4, 1)]
    [InlineData(ModelKind.Task, null, 4, 1)]
    [InlineData(ModelKind.Chat, null, 4, 1)]
    public void SpeechKindsGetOneClientPerSlot(ModelKind kind, string? task, int? slots, int expected)
    {
        var settings = Settings(kind, task, slots);
        Assert.Equal(expected, TaskKindClients.ClientCount(settings));
        if (task is not null)
        {
            Assert.Equal(expected, TaskKindClients.ClientCount(task, settings));
        }
    }

    [Fact]
    public void FootprintCountsActivationsOncePerClient()
    {
        string path = Path.Combine(Path.GetTempPath(), $"sl-footprint-{Guid.NewGuid():N}.bin");
        File.WriteAllBytes(path, new byte[4 << 20]);
        try
        {
            using var services = new ServiceCollection().BuildServiceProvider();
            ModelFootprintOf(1, out var one);
            ModelFootprintOf(3, out var three);
            Assert.Equal(one.WeightBytes, three.WeightBytes);
            Assert.Equal(3 * one.ActivationBytes, three.ActivationBytes);
            Assert.Equal((1L << 20) + (256L << 20), one.ActivationBytes);

            long single = FileFootprint.Estimate(path, [], 1);
            Assert.Equal((4L << 20) + one.ActivationBytes, single);
            Assert.Equal((4L << 20) + three.ActivationBytes, FileFootprint.Estimate(path, [], 3));

            void ModelFootprintOf(int slots, out Runtime.ModelFootprint footprint)
            {
                var context = new HostedModelLoadContext(Settings(ModelKind.Task, ModelKinds.SpeechRecognition, slots, path), new ModelHostingOptions(), null!, services);
                footprint = FileFootprint.EstimateFootprint(context, TestContext.Current.CancellationToken);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Decision_models_are_hosted_as_span_scorers()
    {
        Assert.Equal(typeof(Sharplight.Scoring.ISpanScorer), TaskKindClients.ClientTypes[ModelKinds.SpanScoring]);
        Assert.Equal(ModelKind.Task, TaskKindClients.HostedKind(ModelKinds.SpanScoring));
    }
}
