using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// PaddleOCR PP-OCRv5 (#725) against transformers' native <c>pp_ocrv5_*</c> models: <c>tools/paddleocr-reference.py &lt;det&gt; &lt;rec&gt; ~/models/vision/ppocr-refs</c>
/// (68a2a82ba96a: venv <c>~/venvs/internvl</c>, transformers 5.24 + torchvision + opencv) writes the synthetic page (640 x 448, so the detector's resize is the
/// identity), two text lines at the recognizer's sizes, the detector's probability map and boxes, the recognizer's CTC ids per step and the model card's
/// pipeline result (mobile and server pairs). Checkpoints in <c>~/models/vision/PP-OCRv5_{mobile,server}_{det,rec}_safetensors</c>; skipped when absent.
/// PP-OCRv6 recognizers (#859, <c>PP-OCRv6_{tiny,small,medium}_rec_safetensors</c>) have references from the Mac mini's <c>~/venvs/diffusers</c> (transformers 5.25),
/// which reuses the existing PNGs, paired with the PP-OCRv5 mobile detector.
/// </summary>
public class PaddleOcrTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string Refs = Path.Combine(Home, "models/vision/ppocr-refs");

    private static string Model(string name) => Path.Combine(Home, "models/vision", name);

    private static bool Available(string name) => Directory.Exists(Model(name)) && File.Exists(Path.Combine(Refs, name + ".json"));

    private static JsonElement Reference(string name) => JsonDocument.Parse(File.ReadAllText(Path.Combine(Refs, name + ".json"))).RootElement;

    private static IEnumerable<(string Name, DeviceSlot Slot)> Backends()
    {
        yield return ("cpu", Env.Cpu());
        if (Env.Vulkan() is { } gpu)
        {
            yield return ("gpu", gpu);
        }
    }

    [Fact]
    public void CtcDecodingMergesRepeatsAndDropsBlanks()
    {
        string[] characters = ["blank", "a", "b"];
        float[] logits =
        [
            0, 5, 0, // a
            0, 5, 0, // a (repeat)
            5, 0, 0, // blank
            0, 5, 0, // a again
            0, 0, 5, // b
        ];
        var (text, score) = PaddleOcrRecognizerClient.CtcDecode(logits, 5, 3, characters);
        Assert.Equal("aab", text);
        Assert.InRange(score, 0.98f, 1f);
    }

    /// <summary>
    /// The PP-OCRv6 recognizers' resize (#859, torchvision <c>antialias=False</c>): halving a row takes the mean of each pixel pair, where the antialiased
    /// bilinear filter widens its kernel over four pixels.
    /// </summary>
    [Fact]
    public void BilinearWithoutAntialiasKeepsTheKernelWidth()
    {
        byte[] row = [0, 0, 0, 40, 40, 40, 200, 200, 200, 100, 100, 100, 10, 10, 10, 250, 250, 250, 30, 30, 30, 90, 90, 90];
        var plain = VisionPreprocessor.Resize(row, 8, 1, 4, 1, ImageResampleFilter.BilinearNoAntialias);
        Assert.Equal(new byte[] { 20, 20, 20, 150, 150, 150, 130, 130, 130, 60, 60, 60 }, plain);
        var antialiased = VisionPreprocessor.Resize(row, 8, 1, 4, 1, ImageResampleFilter.Bilinear);
        Assert.NotEqual(plain, antialiased);
        Assert.Equal(ImageResampleFilter.BilinearNoAntialias, ImageProcessorConfig.FromJson(JsonDocument.Parse(new ImageProcessorConfig { Filter = ImageResampleFilter.BilinearNoAntialias }.ToJson().ToJsonString()).RootElement).Filter);
    }

    [Fact]
    public void SizesFollowPaddleOcr()
    {
        // limit_type "min" 64: a 640 x 448 page keeps its size, a small image grows to 64 on its short side, rounded to 32.
        Assert.Equal((640, 448), PaddleOcrRecognizerClient.DetectorSize(640, 448, 64, "min", 4000));
        Assert.Equal((160, 64), PaddleOcrRecognizerClient.DetectorSize(100, 40, 64, "min", 4000));
        Assert.Equal((4000, 1984), PaddleOcrRecognizerClient.DetectorSize(8000, 4000, 64, "min", 4000));
        // Recognizer widths as transformers' get_target_size: short lines keep ceil(48 r) (then padded to 320), long ones floor(48 r).
        Assert.Equal(160, PaddleOcrRecognizerClient.TargetWidth(100, 30, 48, 320, 3200));
        Assert.Equal(640, PaddleOcrRecognizerClient.TargetWidth(640, 48, 48, 320, 3200));
        Assert.Equal(1066, PaddleOcrRecognizerClient.TargetWidth(1000, 45, 48, 320, 3200));
        Assert.Equal(3200, PaddleOcrRecognizerClient.TargetWidth(9000, 45, 48, 320, 3200));
        Assert.Equal(320, PaddleOcrRecognizerClient.GraphWidth(160, 320, 3200));
        Assert.Equal(1120, PaddleOcrRecognizerClient.GraphWidth(1066, 320, 3200));
    }

    [Theory]
    [InlineData("PP-OCRv5_mobile_rec_safetensors")]
    [InlineData("PP-OCRv5_server_rec_safetensors")]
    [InlineData("PP-OCRv6_tiny_rec_safetensors")]
    [InlineData("PP-OCRv6_small_rec_safetensors")]
    [InlineData("PP-OCRv6_medium_rec_safetensors")]
    public async Task RecognizerMatchesTransformers(string name)
    {
        if (!Available(name))
        {
            return;
        }

        var reference = Reference(name);
        foreach (var (backend, slot) in Backends())
        {
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = Model(name), Devices = [slot] }, TestContext.Current.CancellationToken);
            foreach (var line in reference.EnumerateObject())
            {
                int width = int.Parse(line.Name, System.Globalization.CultureInfo.InvariantCulture);
                var image = PngCodec.Read(Path.Combine(Refs, $"sharplight-line-{width}.png"));
                var dimensions = new Dictionary<string, long> { [PpOcrAdapter.RecognizeWidthDimension] = width };
                using var compiled = model.CompileComponent(PpOcrAdapter.RecognizerRole, PpOcrAdapter.RecognizeGraph, null, dimensions, TestContext.Current.CancellationToken);
                var config = model.Description.Component(PpOcrAdapter.RecognizerRole).Config;
                var processor = new ImageProcessor(ImageProcessorConfig.FromJson(config[ImageProcessor.ComponentKey]) with { Width = width, Height = 48 });
                compiled.SetInput<float>(compiled.Graph.Inputs.First(v => v.Input!.Name == "pixels"), processor.Process(image).Planes.Span);
                compiled.Run(new RunParameters());
                var shape = compiled.Graph.Outputs[PpOcrAdapter.LogitsOutput].Shape;
                int steps = (int)shape[0].Fixed;
                int classes = (int)shape[1].Fixed;
                var logits = new float[steps * classes];
                compiled.GetOutput<float>(PpOcrAdapter.LogitsOutput, logits);
                int[] ids = [.. line.Value.GetProperty("ids").EnumerateArray().Select(v => v.GetInt32())];
                float[] probabilities = [.. line.Value.GetProperty("probabilities").EnumerateArray().Select(v => v.GetSingle())];
                Assert.Equal(ids.Length, steps);
                int mismatched = 0;
                double worst = 0;
                for (int t = 0; t < steps; t++)
                {
                    var row = logits.AsSpan(t * classes, classes);
                    int best = 0;
                    for (int i = 1; i < classes; i++)
                    {
                        best = row[i] > row[best] ? i : best;
                    }

                    double sum = 0;
                    for (int i = 0; i < classes; i++)
                    {
                        sum += Math.Exp(row[i] - row[best]);
                    }

                    // Near ties (top probability under 0.5) may flip; elsewhere ids must agree and probabilities closely.
                    if (best != ids[t])
                    {
                        Assert.True(probabilities[t] < 0.5f, $"{name} {backend} width {width} step {t}: {best} vs {ids[t]} (p {probabilities[t]})");
                        mismatched++;
                        continue;
                    }

                    worst = Math.Max(worst, Math.Abs((1 / sum) - probabilities[t]));
                }

                Assert.True(mismatched <= 1, $"{name} {backend} width {width}: {mismatched} steps differ");
                Assert.True(worst < (backend == "cpu" ? 2e-3 : 2e-2), $"{name} {backend} width {width}: probability off by {worst}");

                using var client = new TaskClientProvider([.. Env.TaskFactories()]).Create<ITextRecognizer>(model);
                var result = await client.RecognizeAsync(image, cancellationToken: TestContext.Current.CancellationToken);
                Assert.Equal(line.Value.GetProperty("text").GetString(), result.Text);
                Assert.Null(result.Regions[0].Box);
                Assert.InRange(result.Regions[0].Confidence!.Value, line.Value.GetProperty("score").GetSingle() - 0.02f, line.Value.GetProperty("score").GetSingle() + 0.02f);
            }
        }
    }

    /// <summary>
    /// The page through a detector and its recognizer: mobile (#725), server (#804: HGNetV2 + LKPAN + PFHead), the PP-OCRv6 recognizers (#859) given as the
    /// mobile detector's <c>text-recognizer</c> auxiliary the PP-OCRv6 small / tiny detectors (#860) and the medium one (#861).
    /// </summary>
    [Theory]
    [InlineData("PP-OCRv5_mobile_det_safetensors", "PP-OCRv5_mobile_rec_safetensors")]
    [InlineData("PP-OCRv5_server_det_safetensors", "PP-OCRv5_server_rec_safetensors")]
    // The tiny recognizer reads the space of "Invoice No. 2026" at 0.63 (blank 0.37; the step before 0.53 / 0.47 the other way) in transformers itself,
    // which a crop 1 px off flips: that pair compares the texts without spaces.
    [InlineData("PP-OCRv5_mobile_det_safetensors", "PP-OCRv6_tiny_rec_safetensors", true)]
    [InlineData("PP-OCRv5_mobile_det_safetensors", "PP-OCRv6_small_rec_safetensors")]
    [InlineData("PP-OCRv5_mobile_det_safetensors", "PP-OCRv6_medium_rec_safetensors")]
    // PP-OCRv6 small / tiny detectors (#860: PP-LCNetV4 + the depthwise RSE-FPN), with their own recognizers and v5's mobile one.
    [InlineData("PP-OCRv6_small_det_safetensors", "PP-OCRv6_small_rec_safetensors")]
    [InlineData("PP-OCRv6_tiny_det_safetensors", "PP-OCRv6_tiny_rec_safetensors", true)]
    [InlineData("PP-OCRv6_small_det_safetensors", "PP-OCRv5_mobile_rec_safetensors")]
    // PP-OCRv6 medium detector (#861: PP-LCNetV4 + the server's LKPAN neck + the mobile DB head).
    [InlineData("PP-OCRv6_medium_det_safetensors", "PP-OCRv6_medium_rec_safetensors")]
    public async Task PageMatchesTransformers(string det, string rec, bool ignoreSpaces = false)
    {
        if (!Available(det) || !Directory.Exists(Model(rec)) || !File.Exists(Path.Combine(Refs, $"{det}+{rec}.json")))
        {
            return;
        }

        var detection = Reference(det);
        var pipeline = Reference($"{det}+{rec}");
        var page = PngCodec.Read(Path.Combine(Refs, "sharplight-ocr-page.png"));
        foreach (var (backend, slot) in Backends())
        {
            // The recognizer is found beside the detector (the folder name with _rec for _det) unless it is another release's.
            var options = new TaskLoadOptions { ModelPath = Model(det), Devices = [slot] };
            if (det.Replace("_det", "_rec", StringComparison.Ordinal) != rec)
            {
                options.Auxiliary[AuxiliaryRoles.TextRecognizer] = Model(rec);
            }

            using var model = TaskModel.Load(TestHost.Loader, options, TestContext.Current.CancellationToken);
            var dimensions = new Dictionary<string, long> { [PpOcrAdapter.DetectHeightDimension] = page.Height, [PpOcrAdapter.DetectWidthDimension] = page.Width };
            using (var compiled = model.CompileComponent(PpOcrAdapter.DetectorRole, PpOcrAdapter.DetectGraph, null, dimensions, TestContext.Current.CancellationToken))
            {
                var config = model.Description.Component(PpOcrAdapter.DetectorRole).Config;
                var processor = new ImageProcessor(ImageProcessorConfig.FromJson(config[ImageProcessor.ComponentKey]) with { Width = page.Width, Height = page.Height });
                compiled.SetInput<float>(compiled.Graph.Inputs.First(v => v.Input!.Name == "pixels"), processor.Process(page).Planes.Span);
                compiled.Run(new RunParameters());
                var map = new float[page.Width * page.Height];
                compiled.GetOutput<float>(PpOcrAdapter.ProbabilitiesOutput, map);
                int stride = detection.GetProperty("stride").GetInt32();
                double worst = 0;
                int y = 0;
                foreach (var row in detection.GetProperty("probabilities").EnumerateArray())
                {
                    int x = 0;
                    foreach (var value in row.EnumerateArray())
                    {
                        worst = Math.Max(worst, Math.Abs(map[(y * stride * page.Width) + (x * stride)] - value.GetSingle()));
                        x++;
                    }

                    y++;
                }

                Assert.True(worst < (backend == "cpu" ? 2e-3 : 2e-2), $"{backend}: probability map off by {worst}");
                var boxes = TextDetectionPostProcessing.Boxes(map, page.Width, page.Height, page.Width, page.Height);
                var expected = detection.GetProperty("boxes").EnumerateArray().Select(Quad).ToList();
                Assert.Equal(expected.Count, boxes.Count);
                foreach (var box in boxes)
                {
                    var corners = box.Corners.Select(p => (p.X, p.Y)).ToArray();
                    Assert.Contains(expected, e => e.Zip(corners).All(pair => Math.Abs(pair.First.X - pair.Second.X) <= 1 && Math.Abs(pair.First.Y - pair.Second.Y) <= 1));
                }
            }

            using var client = new TaskClientProvider([.. Env.TaskFactories()]).Create<ITextRecognizer>(model);
            var result = await client.RecognizeAsync(page, cancellationToken: TestContext.Current.CancellationToken);
            string Text(string t) => ignoreSpaces ? t.Replace(" ", "", StringComparison.Ordinal) : t;
            var texts = pipeline.GetProperty("texts").EnumerateArray().Select(t => Text(t.GetString()!)).ToList();
            Assert.Equal(texts.Order(StringComparer.Ordinal), result.Regions.Select(r => Text(r.Text)).Order(StringComparer.Ordinal));
            // Reading order: top to bottom.
            Assert.Equal("Sharplight reads text", result.Regions[0].Text);
            Assert.Equal("Rotated 42 line", result.Regions[^1].Text);
            Assert.All(result.Regions, r => Assert.NotNull(r.Box));
        }
    }

    /// <summary>The pair saved as one <c>.slm</c> (detector and recognizer merged) still reads the page: its graphs are rebuilt per size from the package.</summary>
    [Theory]
    [InlineData("PP-OCRv5_mobile_det_safetensors", "PP-OCRv5_mobile_rec_safetensors")]
    [InlineData("PP-OCRv5_server_det_safetensors", "PP-OCRv5_server_rec_safetensors")]
    [InlineData("PP-OCRv6_small_det_safetensors", "PP-OCRv6_small_rec_safetensors")]
    [InlineData("PP-OCRv6_medium_det_safetensors", "PP-OCRv6_medium_rec_safetensors")]
    public async Task PageFromPackage(string det, string rec)
    {
        if (!Available(det) || !File.Exists(Path.Combine(Refs, $"{det}+{rec}.json")))
        {
            return;
        }

        string scratch = Path.Combine(Path.GetTempPath(), "sl-ppocr-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(scratch);
        try
        {
            string path = Path.Combine(scratch, "model.slm");
            TestHost.Packages.Convert(Model(det), path, cancellationToken: TestContext.Current.CancellationToken);
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
            using var client = new TaskClientProvider([.. Env.TaskFactories()]).Create<ITextRecognizer>(model);
            var page = PngCodec.Read(Path.Combine(Refs, "sharplight-ocr-page.png"));
            var result = await client.RecognizeAsync(page, cancellationToken: TestContext.Current.CancellationToken);
            var texts = Reference($"{det}+{rec}").GetProperty("texts").EnumerateArray().Select(t => t.GetString()!);
            Assert.Equal(texts.Order(StringComparer.Ordinal), result.Regions.Select(r => r.Text).Order(StringComparer.Ordinal));
        }
        finally
        {
            Directory.Delete(scratch, recursive: true);
        }
    }

    /// <summary>A PP-OCRv6 recognizer (#859) saved as a <c>.slm</c> reads both lines as transformers does (backbone layout, head and processor from the package).</summary>
    [Theory]
    [InlineData("PP-OCRv6_tiny_rec_safetensors")]
    [InlineData("PP-OCRv6_small_rec_safetensors")]
    public async Task RecognizerFromPackage(string name)
    {
        if (!Available(name))
        {
            return;
        }

        string scratch = Path.Combine(Path.GetTempPath(), "sl-ppocr-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(scratch);
        try
        {
            string path = Path.Combine(scratch, "model.slm");
            TestHost.Packages.Convert(Model(name), path, cancellationToken: TestContext.Current.CancellationToken);
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
            using var client = new TaskClientProvider([.. Env.TaskFactories()]).Create<ITextRecognizer>(model);
            foreach (var line in Reference(name).EnumerateObject())
            {
                var image = PngCodec.Read(Path.Combine(Refs, $"sharplight-line-{line.Name}.png"));
                var result = await client.RecognizeAsync(image, cancellationToken: TestContext.Current.CancellationToken);
                Assert.Equal(line.Value.GetProperty("text").GetString(), result.Text);
            }
        }
        finally
        {
            Directory.Delete(scratch, recursive: true);
        }
    }

    /// <summary>
    /// The text-line orientation classifiers (#806) alone, as image classifiers, against transformers' <c>pp_lcnet</c>
    /// (<c>tools/paddleocr-textline-ori-reference.py &lt;cls&gt;... ~/models/vision/ppocr-refs</c>): the two lines upright and turned upside down.
    /// </summary>
    [Theory]
    [InlineData("PP-LCNet_x1_0_textline_ori_safetensors")]
    [InlineData("PP-LCNet_x0_25_textline_ori_safetensors")]
    public async Task OrientationClassifierMatchesTransformers(string name)
    {
        if (!Available(name))
        {
            return;
        }

        var reference = Reference(name);
        foreach (var (backend, slot) in Backends())
        {
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = Model(name), Devices = [slot] }, TestContext.Current.CancellationToken);
            Assert.Equal(PpLcNetClassifierAdapter.Architecture, model.Definition.Architecture);
            using var client = new TaskClientProvider([.. Env.TaskFactories()]).Create<IImageClassifier>(model);
            foreach (var line in reference.EnumerateObject())
            {
                var image = PngCodec.Read(Path.Combine(Refs, line.Name + ".png"));
                var result = await client.ClassifyAsync(image, new ImageClassificationOptions { TopK = 0 }, TestContext.Current.CancellationToken);
                Assert.Equal(line.Value.GetProperty("label").GetString(), result.Predictions[0].Label);
                float[] expected = [.. line.Value.GetProperty("logits").EnumerateArray().Select(v => v.GetSingle())];
                double scale = expected.Max(v => Math.Abs(v));
                foreach (var prediction in result.Predictions)
                {
                    double error = Math.Abs(prediction.Logit - expected[prediction.Index]) / scale;
                    Assert.True(error < (backend == "cpu" ? 1e-3 : 1e-2), $"{name} {backend} {line.Name} class {prediction.Index}: {prediction.Logit} vs {expected[prediction.Index]}");
                }
            }
        }
    }

    /// <summary>
    /// The mobile pair with a text-line orientation classifier (#806) reads the synthetic page turned upside down: every crop is classified and turned
    /// before it is read, so the texts are the upright page's. Also checks that the classifier beside the detector is found on its own and survives a package.
    /// </summary>
    [Fact]
    public async Task UpsideDownPageReadsWithOrientation()
    {
        const string det = "PP-OCRv5_mobile_det_safetensors";
        const string rec = "PP-OCRv5_mobile_rec_safetensors";
        const string cls = "PP-LCNet_x1_0_textline_ori_safetensors";
        if (!Available(det) || !Directory.Exists(Model(cls)) || !File.Exists(Path.Combine(Refs, $"{det}+{rec}.json")))
        {
            return;
        }

        var page = PngCodec.Read(Path.Combine(Refs, "sharplight-ocr-page.png"));
        var turned = new RgbImage(page.Width, page.Height, PaddleOcrRecognizerClient.Turn(page.Rgb.Span));
        var texts = Reference($"{det}+{rec}").GetProperty("texts").EnumerateArray().Select(t => t.GetString()!).Order(StringComparer.Ordinal).ToList();
        foreach (var (backend, slot) in Backends())
        {
            var options = new TaskLoadOptions { ModelPath = Model(det), Devices = [slot] };
            options.Auxiliary[AuxiliaryRoles.TextLineOrientation] = Model(cls);
            using var model = TaskModel.Load(TestHost.Loader, options, TestContext.Current.CancellationToken);
            Assert.True(model.Description.TryGetComponent(PpOcrAdapter.OrientationRole, out _));
            using var client = new TaskClientProvider([.. Env.TaskFactories()]).Create<ITextRecognizer>(model);
            var result = await client.RecognizeAsync(turned, cancellationToken: TestContext.Current.CancellationToken);
            Assert.Equal(texts, result.Regions.Select(r => r.Text).Order(StringComparer.Ordinal));
            // Reading order is the turned page's: the upright page's last line comes first.
            Assert.Equal("Rotated 42 line", result.Regions[0].Text);
            var upright = await client.RecognizeAsync(page, cancellationToken: TestContext.Current.CancellationToken);
            Assert.Equal(texts, upright.Regions.Select(r => r.Text).Order(StringComparer.Ordinal));
        }

        // Beside the detector (a sibling *textline_ori* folder) the classifier is found without being named, and a saved package keeps it.
        string scratch = Path.Combine(Path.GetTempPath(), "sl-ppocr-ori-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(scratch);
        try
        {
            string path = Path.Combine(scratch, "model.slm");
            TestHost.Packages.Convert(Model(det), path, cancellationToken: TestContext.Current.CancellationToken);
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
            Assert.True(model.Description.TryGetComponent(PpOcrAdapter.OrientationRole, out _));
            using var client = new TaskClientProvider([.. Env.TaskFactories()]).Create<ITextRecognizer>(model);
            var result = await client.RecognizeAsync(turned, cancellationToken: TestContext.Current.CancellationToken);
            Assert.Equal(texts, result.Regions.Select(r => r.Text).Order(StringComparer.Ordinal));
        }
        finally
        {
            Directory.Delete(scratch, recursive: true);
        }
    }

    [Fact]
    public void TurnReversesThePixelOrder()
    {
        byte[] rgb = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        Assert.Equal(new byte[] { 7, 8, 9, 4, 5, 6, 1, 2, 3 }, PaddleOcrRecognizerClient.Turn(rgb));
    }

    private static (float X, float Y)[] Quad(JsonElement box)
        => [.. box.EnumerateArray().Select(p => (p[0].GetSingle(), p[1].GetSingle()))];
}
