using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Per-pixel segmenters through the task layer, against transformers (<c>tools/vision-reference.py</c> writes the class scores and the label map at the input size
/// next to the checkpoint). Skipped when the checkpoint or its reference is not present.
/// </summary>
public class SemanticSegmenterTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    private static string Model(string name)
        => Path.Combine(Home, Directory.Exists(Path.Combine(Home, "models/vision", name)) ? "models/vision" : Directory.Exists(Path.Combine(Home, "models/vision-sweep", name)) ? "models/vision-sweep" : "models/vision-r6", name);

    private static bool Available(string name) => File.Exists(Path.Combine(Model(name), "sharplight-reference.json"));

    [Fact]
    public void ResultDescribesClassesAndMasks()
    {
        var result = new SemanticSegmentationResult(2, 2, new int[] { 0, 1, 1, 1 }, ["wall", "sky"]);
        Assert.Equal("sky", result.NameOf(1));
        Assert.Equal("class 7", result.NameOf(7));
        Assert.Equal([0, 255, 255, 255], result.Mask(1).ToArray());
        Assert.Equal(("sky", 3), (result.Classes[0].Name, result.Classes[0].Pixels));
    }

    [Theory]
    [InlineData("BiRefNet")]
    [InlineData("RMBG-2.0")]
    public async Task MatteMatchesReference(string name)
    {
        if (!Available(name))
        {
            return;
        }

        var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(Model(name), "sharplight-reference.json"))).RootElement;
        var expected = reference.GetProperty("logits").EnumerateArray().Select(v => v.GetSingle()).ToArray();
        var image = PngCodec.Read(Path.Combine(Model(name), "sharplight-sample.png"));
        var backends = new List<(string, DeviceSlot)>();
        if (Env.Vulkan() is { } vulkan)
        {
            backends.Add(("vulkan", vulkan));
        }

        if (Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_CPU") == "1")
        {
            backends.Add(("cpu", Env.Cpu()));
        }

        foreach (var (backend, slot) in backends)
        {
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = Model(name), Devices = [slot] }, TestContext.Current.CancellationToken);
            Assert.Equal("image-segmentation-semantic", model.Description.Kind);
            using var segmenter = new TaskClientProvider([.. Env.TaskFactories()]).Create<ISemanticSegmenter>(model);
            var result = await segmenter.SegmentAsync(image, new SemanticSegmentationOptions { IncludeLogits = true }, TestContext.Current.CancellationToken);
            float[] logits = result.Logits.ToArray();
            var (maxAbs, _, rms) = Env.Compare(logits, expected);
            Assert.False(result.Alpha.IsEmpty);
            int agree = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                agree += (logits[i] > 0) == (expected[i] > 0) ? 1 : 0;
            }

            double agreement = (double)agree / expected.Length;
            TestContext.Current.SendDiagnosticMessage($"{name} {backend}: matte logits relative rms {rms:e2}, max abs {maxAbs:e2}, foreground agreement {agreement:p3}");
            var (alphaMax, _, alphaRms) = Env.Compare([.. logits.Select(Sigmoid)], [.. expected.Select(Sigmoid)]);
            TestContext.Current.SendDiagnosticMessage($"{name} {backend}: alpha max abs {alphaMax:e2}, relative rms {alphaRms:e2}");
            int off = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                off += MathF.Abs(Sigmoid(logits[i]) - Sigmoid(expected[i])) > 0.05f ? 1 : 0;
            }

            TestContext.Current.SendDiagnosticMessage($"{name} {backend}: {off} of {expected.Length} pixels with alpha difference above 0.05");
            Assert.True(alphaMax < 0.01f && off == 0, $"{backend}: {off} pixels with an alpha difference above 0.05 (max {alphaMax})");
            Assert.True(agreement > 0.999, $"{backend}: foreground agreement {agreement}");
        }
    }

    private static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    [Theory]
    [InlineData("segformer-b0-finetuned-ade-512-512")]
    [InlineData("segformer-b5-finetuned-ade-640-640")]
    [InlineData("segformer-b2-finetuned-cityscapes-1024-1024")]
    public async Task SegmenterMatchesTransformers(string name)
    {
        if (!Available(name))
        {
            return;
        }

        var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(Model(name), "sharplight-reference.json"))).RootElement;
        var expectedLogits = reference.GetProperty("logits").EnumerateArray().Select(v => v.GetSingle()).ToArray();
        var expectedLabels = reference.GetProperty("label_map").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var image = PngCodec.Read(Path.Combine(Model(name), "sharplight-sample.png"));
        var backends = new List<(string, DeviceSlot)> { ("cpu", Env.Cpu()) };
        if (Env.Vulkan() is { } vulkan)
        {
            backends.Add(("vulkan", vulkan));
        }

        foreach (var (backend, slot) in backends)
        {
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = Model(name), Devices = [slot] }, TestContext.Current.CancellationToken);
            Assert.Equal("image-segmentation-semantic", model.Description.Kind);
            using var segmenter = new TaskClientProvider([.. Env.TaskFactories()]).Create<ISemanticSegmenter>(model);
            var result = await segmenter.SegmentAsync(image, new SemanticSegmentationOptions { IncludeLogits = true }, TestContext.Current.CancellationToken);
            var (maxAbs, _, rms) = Env.Compare(result.Logits.ToArray(), expectedLogits);
            int agree = 0;
            for (int i = 0; i < expectedLabels.Length; i++)
            {
                agree += result.Labels.Span[i] == expectedLabels[i] ? 1 : 0;
            }

            double agreement = (double)agree / expectedLabels.Length;
            TestContext.Current.SendDiagnosticMessage($"{name} {backend}: logits relative rms {rms:e2}, max abs {maxAbs:e2}, label agreement {agreement:p3}, top class {result.Classes[0].Name}");
            Assert.Equal(image.Width * image.Height, result.Labels.Length);
            Assert.True(rms < 5e-3, $"{backend}: logits relative rms {rms}, max abs {maxAbs}");
            Assert.True(agreement > 0.995, $"{backend}: label agreement {agreement}");
        }
    }

    /// <summary>
    /// Mask2Former as a semantic segmenter: the scores (transformers' semantic post-processing before its resize, compared on every 101st value) and the label map
    /// at the image size, on the CPU and the test GPU, from the checkpoint folder and (tiny) from an <c>.slm</c> package. The reference image is 384 x 384, the
    /// processor's size, so both sides see the same pixels: after the host's 8-bit resize of a 640 x 480 photo the scores differ by 0.6 % (tiny) / 3 % (large)
    /// relative rms, as much as transformers' own scores move under noise of that size (2.6 % / 8 %). The <c>tiny-mask2former-resnet-*</c> folders are random
    /// checkpoints on transformers' ResNet backbone from <c>tools/make-tiny-mask2former-resnet.py</c> (#790: no ResNet Mask2Former is published), <c>tiny-mask2former-dinat</c>
    /// one on DiNAT from <c>tools/make-tiny-mask2former-dinat.py</c> (#971).
    /// </summary>
    [Theory]
    [InlineData("mask2former-swin-tiny-ade-semantic", false)]
    [InlineData("mask2former-swin-large-ade-semantic", false)]
    [InlineData("mask2former-swin-tiny-ade-semantic", true)]
    [InlineData("tiny-mask2former-resnet-bottleneck", false)]
    [InlineData("tiny-mask2former-resnet-basic", true)]
    [InlineData("tiny-mask2former-dinat", false)]
    [InlineData("tiny-mask2former-dinat", true)]
    public async Task Mask2FormerMatchesTransformers(string name, bool package)
    {
        if (!Available(name))
        {
            return;
        }

        string dir = Path.Combine(Path.GetTempPath(), "sl-slm-" + Guid.NewGuid().ToString("N"));
        string path = Model(name);
        if (package)
        {
            Directory.CreateDirectory(dir);
            path = Path.Combine(dir, "model.slm");
            TestHost.Packages.Convert(Model(name), path, cancellationToken: TestContext.Current.CancellationToken);
        }

        try
        {
            await CheckMask2Former(name, path);
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
        }
    }

    private static async Task CheckMask2Former(string name, string path)
    {
        var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(Model(name), "sharplight-reference.json"))).RootElement;
        var expectedScores = reference.GetProperty("scores_sample").EnumerateArray().Select(v => v.GetSingle()).ToArray();
        int stride = reference.GetProperty("scores_stride").GetInt32();
        var expectedLabels = reference.GetProperty("label_map").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var image = PngCodec.Read(Path.Combine(Model(name), "sharplight-sample.png"));
        var backends = new List<(string, DeviceSlot)> { ("cpu", Env.Cpu()) };
        if (Env.Vulkan() is { } gpu)
        {
            backends.Add(("gpu", gpu));
        }

        foreach (var (backend, slot) in backends)
        {
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [slot] });
            Assert.Equal("image-segmentation-semantic", model.Description.Kind);
            using var segmenter = new TaskClientProvider([.. Env.TaskFactories()]).Create<ISemanticSegmenter>(model);
            var result = await segmenter.SegmentAsync(image, new SemanticSegmentationOptions { IncludeLogits = true }, TestContext.Current.CancellationToken);
            var logits = result.Logits;
            var scores = Enumerable.Range(0, expectedScores.Length).Select(i => logits.Span[i * stride]).ToArray();
            var (maxAbs, _, rms) = Env.Compare(scores, expectedScores);
            int agree = 0;
            for (int i = 0; i < expectedLabels.Length; i++)
            {
                agree += result.Labels.Span[i] == expectedLabels[i] ? 1 : 0;
            }

            double agreement = (double)agree / expectedLabels.Length;
            TestContext.Current.SendDiagnosticMessage($"{name} {Path.GetExtension(path)} {backend}: scores relative rms {rms:e2}, max abs {maxAbs:e2}, label agreement {agreement:p3}, top classes {string.Join(", ", result.Classes.Take(3).Select(c => c.Name))}");
            Assert.Equal(image.Width * image.Height, result.Labels.Length);
            Assert.True(rms < 1e-3, $"{backend}: scores relative rms {rms}, max abs {maxAbs}");
            Assert.True(agreement > 0.999, $"{backend}: label agreement {agreement}");
        }
    }
}
