using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm;
using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// Footprints of OCR models from their graphs (#2469): PaddleOCR counts its detector at the built page size beside the recognizer, where the file
/// rule (weights × 1.25 + 256 MiB) was under the detector's activations alone.
/// </summary>
public sealed class OcrFootprintTests
{
    private static readonly string PpOcr = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
        "models", "vision", "PP-OCRv5_server_det_safetensors");

    [Fact]
    public void PaddleOcrCountsTheDetectorAndTheRecognizer()
    {
        Assert.SkipUnless(File.Exists(Path.Combine(PpOcr, "model.safetensors")), "PP-OCRv5_server_det_safetensors missing");
        using var services = new ServiceCollection().AddSharplight().BuildServiceProvider();
        var options = TaskLoadOptions.ForKind(ModelKinds.Ocr);
        options.ModelPath = PpOcr;
        var token = TestContext.Current.CancellationToken;
        var hosted = TaskFootprint.FromGraphs(ModelKinds.Ocr, options, null, services, 1, token);
        Assert.NotNull(hosted);

        using var model = TaskModel.Load(services.GetRequiredService<ModelLoader>(), options, token);
        var detector = model.EstimateComponent(PpOcrAdapter.DetectorRole, PpOcrAdapter.DetectGraph);
        var recognizer = model.EstimateComponent(PpOcrAdapter.RecognizerRole, PpOcrAdapter.RecognizeGraph);
        // Both graphs' activations (their granules counted once and their split partials each: at least the activations less one granule, #2512).
        Assert.True(hosted.Value.ActivationBytes >= detector.ActivationBytes + recognizer.ActivationBytes - PlacementPlanner.GranuleBytes, hosted.Value.ToString());
        Assert.True(hosted.Value.Total > FileFootprint.Estimate(PpOcr, []), $"{hosted.Value} is not above the file rule");
    }

    [Fact]
    public void LanguageModelRecognizersCountTheGranuleOnce()
    {
        string path = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "GLM-OCR");
        Assert.SkipUnless(File.Exists(Path.Combine(path, "model.safetensors")), "GLM-OCR missing");
        using var services = new ServiceCollection().AddSharplight().BuildServiceProvider();
        var options = TaskLoadOptions.ForKind(ModelKinds.Ocr);
        options.ModelPath = path;
        using var model = TaskModel.Load(services.GetRequiredService<ModelLoader>(), options, TestContext.Current.CancellationToken);
        var estimate = services.GetRequiredService<TaskClientProvider>().EstimateFootprint(typeof(ITextRecognizer), model);
        Assert.NotNull(estimate);

        // #2658: the session and the vision tower each carry the pool granule; the client counts it once, the vision graph's split partials in
        // place of the second (at most the cap).
        using var llm = new LlmModel(model, leaveOpen: true);
        var session = llm.EstimateSession(WellKnown.DecodeMultimodalGraph);
        var vision = llm.EstimateVisionFootprint();
        Assert.Equal(session.WeightBytes + vision.WeightBytes, estimate.Value.WeightBytes);
        Assert.Equal(session.StateBytes + vision.StateBytes, estimate.Value.StateBytes);
        long both = session.ActivationBytes + vision.ActivationBytes - PlacementPlanner.GranuleBytes;
        Assert.InRange(estimate.Value.ActivationBytes, both, both + PlacementPlanner.SplitPartialCapBytes);
    }
}
