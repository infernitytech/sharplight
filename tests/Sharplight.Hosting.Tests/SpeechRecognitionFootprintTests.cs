using Microsoft.Extensions.DependencyInjection;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// Footprints of speech recognizers from their graphs (#2469): an encoder-decoder recognizer counts its encoder and its decoder with the KV cache,
/// a transducer its encoder, prediction and joint graphs; sized from definitions loaded without devices.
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
        var encoder = model.EstimateComponent(ModelComponentRoles.Encoder);
        var decoder = model.EstimateComponent(ModelComponentRoles.Decoder);
        Assert.True(decoder.StateBytes > 0, "the decoder's KV cache");
        Assert.Equal(encoder.Total + decoder.Total, estimate.Value.Total);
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
        long expected = model.EstimateComponent(ModelComponentRoles.Encoder).Total
            + model.EstimateComponent(ModelComponentRoles.Decoder, WellKnown.TransducerPredictGraph).Total
            + model.EstimateComponent(ModelComponentRoles.Decoder, WellKnown.TransducerJointGraph).Total;
        Assert.Equal(expected, estimate.Value.Total);
    }

    private static TaskModel Load(IServiceProvider services, string path)
    {
        var options = TaskLoadOptions.ForKind(ModelKinds.SpeechRecognition);
        options.ModelPath = path;
        return TaskModel.Load(services.GetRequiredService<ModelLoader>(), options, TestContext.Current.CancellationToken);
    }
}
