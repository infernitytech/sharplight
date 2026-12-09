using Microsoft.Extensions.DependencyInjection;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// Footprints of speech recognizers from their graphs (#2469): an encoder-decoder recognizer counts its encoder and its decoder with the KV cache,
/// a transducer its encoder, prediction and joint graphs, an audio language model its encoder and the language model's session; sized from
/// definitions loaded without devices. Each graph counts its split partials, the pool granule of their estimates once (#2512).
/// </summary>
public sealed class SpeechRecognitionFootprintTests
{
    private static readonly string Hf = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf");

    [Fact]
    public void EncoderDecoderRecognizersCountTheEncoderAndTheDecoder()
    {
        string path = Path.Combine(Hf, "whisper-tiny");
        Assert.SkipUnless(File.Exists(Path.Combine(path, "model.safetensors")), "whisper-tiny missing");
        using var services = new ServiceCollection().AddSharplight().BuildServiceProvider();
        using var model = Load(services, path);
        var provider = services.GetRequiredService<TaskClientProvider>();
        var estimate = provider.EstimateFootprint(typeof(ISpeechRecognizer), model);
        Assert.NotNull(estimate);
        var decoder = model.EstimateComponent(ModelComponentRoles.Decoder);
        Assert.True(decoder.StateBytes > 0, "the decoder's KV cache");

        // #2512: each graph with its split partials, the pool granule once.
        long expected = GraphFootprintParts.Total(model, (ModelComponentRoles.Encoder, model.Description.Component(ModelComponentRoles.Encoder).Graphs[0]),
            (ModelComponentRoles.Decoder, model.Description.Component(ModelComponentRoles.Decoder).Graphs[0]));
        Assert.True(expected < model.EstimateComponent(ModelComponentRoles.Encoder).Total + decoder.Total, "the granule counts once");
        Assert.Equal(expected, estimate.Value.Total);
    }

    [Fact]
    public void TransducersCountThePredictionAndJointGraphs()
    {
        string path = Path.Combine(Hf, "GigaAM-v3-rnnt");
        Assert.SkipUnless(File.Exists(Path.Combine(path, "pytorch_model.bin")), "GigaAM-v3-rnnt missing");
        using var services = new ServiceCollection().AddSharplight().BuildServiceProvider();
        using var model = Load(services, path);
        var provider = services.GetRequiredService<TaskClientProvider>();
        var estimate = provider.EstimateFootprint(typeof(ISpeechRecognizer), model);
        Assert.NotNull(estimate);
        long expected = GraphFootprintParts.Total(model, (ModelComponentRoles.Encoder, model.Description.Component(ModelComponentRoles.Encoder).Graphs[0]),
            (ModelComponentRoles.Decoder, WellKnown.TransducerPredictGraph), (ModelComponentRoles.Decoder, WellKnown.TransducerJointGraph));
        Assert.Equal(expected, estimate.Value.Total);
    }

    [Fact]
    public void AudioLanguageRecognizersCountTheLanguageModelSession()
    {
        string path = Path.Combine(Hf, "Qwen3-ASR-0.6B");
        Assert.SkipUnless(File.Exists(Path.Combine(path, "model.safetensors")), "Qwen3-ASR-0.6B missing");
        using var services = new ServiceCollection().AddSharplight().BuildServiceProvider();
        using var model = Load(services, path);
        var estimate = services.GetRequiredService<TaskClientProvider>().EstimateFootprint(typeof(ISpeechRecognizer), model);
        Assert.NotNull(estimate);

        // The session over the multimodal decode graph is compiled by the LlmModel view, outside the model's component compilations: its KV cache is
        // the state, and its weights (the language model) are most of the model's.
        var encoder = model.EstimateComponent(ModelComponentRoles.Encoder);
        Assert.True(estimate.Value.StateBytes > encoder.StateBytes, estimate.Value.ToString());
        Assert.True(estimate.Value.WeightBytes > 2 * encoder.WeightBytes, estimate.Value.ToString());

        // The host sizes the kind from the graphs, per client.
        var options = TaskLoadOptions.ForKind(ModelKinds.SpeechRecognition);
        options.ModelPath = path;
        var token = TestContext.Current.CancellationToken;
        var one = Hosting.Loaders.TaskFootprint.FromGraphs(ModelKinds.SpeechRecognition, options, null, services, 1, token);
        var two = Hosting.Loaders.TaskFootprint.FromGraphs(ModelKinds.SpeechRecognition, options, null, services, 2, token);
        Assert.Equal(estimate, one);
        Assert.Equal(one!.Value.WeightBytes, two!.Value.WeightBytes);
        Assert.Equal(2 * one.Value.StateBytes, two.Value.StateBytes);
        Assert.Equal(2 * one.Value.ActivationBytes - Runtime.PlacementPlanner.GranuleBytes, two.Value.ActivationBytes);
    }

    private static TaskModel Load(IServiceProvider services, string path)
    {
        var options = TaskLoadOptions.ForKind(ModelKinds.SpeechRecognition);
        options.ModelPath = path;
        return TaskModel.Load(services.GetRequiredService<ModelLoader>(), options, TestContext.Current.CancellationToken);
    }
}
