using Sharplight.Llm;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The open engine's footprint with image input (#2333): its sessions share one vision encoder, which encodes one image at a time, so the
/// encoder's weights and workspace count once however many sessions there are (counted per session, 4 sessions of Gemma 4 E2B with 2,560 image
/// tokens were estimated at 13.8 GB, 7.4 GB loaded), and the estimate still covers what the engine allocates at 1 and 4 sessions.
/// Tiny random Gemma 3 VL GGUF + mmproj on the CPU; skipped when the files are absent.
/// </summary>
[Collection("RealModel")]
public class SequentialEngineFootprintTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf");
    private static readonly string Gguf = Path.Combine(Models, "tiny-random-gemma3-vl-f32.gguf");
    private static readonly string Mmproj = Path.Combine(Models, "mmproj-tiny-random-gemma3-vl-f32.gguf");
    private const int Context = 512;

    private static LlmModel Load(IComputeDevice device) => new(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
    {
        ModelPath = Gguf,
        Auxiliary = { [AuxiliaryRoles.Mmproj] = Mmproj },
        Devices = [new DeviceSlot { Device = device }],
        ContextLength = Context,
        MaxBatchTokens = 128,
        ImageTokens = new ImageTokenLimits(null, 256),
    }, cancellationToken: TestContext.Current.CancellationToken));

    private static ModelFootprint Estimate(LlmModel model, int sessions, bool images)
        => SequentialEngineFactory.Default.EstimateFootprint(model, new ChatModelOptions { MaxConcurrentRequests = sessions, RgbImage = images }, Context, []);

    [Fact]
    public void TheVisionEncoderCountsOnce_AndTheEstimateCoversTheLoadedEngine()
    {
        Assert.SkipUnless(File.Exists(Gguf) && File.Exists(Mmproj), "tiny-random-gemma3-vl GGUF or mmproj not available");
        var cpu = TestHost.Providers.Discover().First(x => x.Provider.Name == "cpu").Provider;
        using var device = cpu.OpenDevice(TestHost.DefaultDevice(cpu)!, new DeviceOptions());
        using var model = Load(device);
        var withImages = new ChatModelOptions { RgbImage = true };
        Assert.True(ChatEngineBuilder.TakesImages(model, withImages), "the tiny model serves images");
        var vision = model.EstimateVisionFootprint();
        Assert.True(vision.ActivationBytes > 0);

        // One session: the text decoder, the media embedding rows of its multimodal graph and the encoder.
        var text1 = Estimate(model, 1, images: false);
        var media1 = Estimate(model, 1, images: true);
        Assert.Equal(text1.WeightBytes + vision.WeightBytes, media1.WeightBytes);
        Assert.Equal(text1.ActivationBytes + model.MediaRowBytes + vision.ActivationBytes, media1.ActivationBytes);

        // Each further session adds a decoder's state and activations (with its embedding rows), never the encoder's workspace again.
        var text4 = Estimate(model, 4, images: false);
        var media4 = Estimate(model, 4, images: true);
        Assert.Equal(media1.WeightBytes, media4.WeightBytes);
        Assert.Equal(text4.StateBytes, media4.StateBytes);
        Assert.Equal(text4.ActivationBytes - text1.ActivationBytes + 3 * model.MediaRowBytes, media4.ActivationBytes - media1.ActivationBytes);
        // The weights' scratch share is the engine's: a further session adds less than a whole one-session decoder.
        Assert.True(text4.ActivationBytes - text1.ActivationBytes < 3 * text1.ActivationBytes);

        foreach (int sessions in new[] { 1, 4 })
        {
            using var engine = model.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = sessions, RgbImage = true });
            var estimate = sessions == 1 ? media1 : media4;
            Console.Error.WriteLine($"[estimate] sessions={sessions}: {estimate}; loaded {engine.DeviceMemoryBytes / 1048576.0:F1} MiB");
            Assert.True(engine.DeviceMemoryBytes > 0);
            Assert.True(estimate.Total >= engine.DeviceMemoryBytes, $"estimate {estimate} below the loaded {engine.DeviceMemoryBytes} bytes");
        }
    }
}
