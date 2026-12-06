using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// OneFormer on Swin at transformers' aspect-preserving input size (#1863): the processor's shortest-edge resize with its longest-edge cap
/// (<see cref="AspectResize"/>), graphs rebuilt per input size, Swin's zero padding of sizes that are not multiples of 32. References from
/// <c>tools/vision-reference.py MODEL IMAGE --suffix -aspect</c> on a non-square image (<c>sharplight-reference-aspect.json</c> /
/// <c>sharplight-sample-aspect.png</c> next to the checkpoint; <c>-aspect32</c>: a 640 x 421 crop that resizes to 800 x 1216, no padding); skipped without them or the
/// checkpoint. transformers 5.x runs <c>OneFormerImageProcessor</c> on its torchvision backend while the importer emulates Pillow (the class name has no
/// "Fast"; follow-up #1883): resized images differ by 1 LSB on ~0.2 % of the pixels, which OneFormer's masked attention amplifies past 1e-2 (transformers itself
/// moves 2.6e-2 under 1e-4 input noise). So the graph checks process with torchvision semantics (strict bounds), the client checks use the model's processor.
/// </summary>
public class OneFormerAspectTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    private static string Model(string name) => Path.Combine(Home, "models/vision", name);

    /// <summary>transformers' <c>get_size_with_aspect_ratio</c> (values printed by transformers 5.27).</summary>
    [Theory]
    [InlineData(426, 640, 800, 1333, 800, 1201)]
    [InlineData(480, 640, 800, 1333, 800, 1066)]
    [InlineData(640, 426, 800, 1333, 1201, 800)]
    [InlineData(1024, 2048, 1024, 2048, 1024, 2048)]
    [InlineData(1000, 3000, 800, 1333, 444, 1333)]
    [InlineData(333, 1000, 1024, 2048, 682, 2048)]
    [InlineData(300, 451, 800, 1333, 800, 1202)]
    [InlineData(800, 800, 800, 1333, 800, 800)]
    [InlineData(64, 64, 640, 2560, 640, 640)]
    public void OutputSizeFollowsTransformers(int height, int width, int shortest, int longest, int expectedHeight, int expectedWidth)
        => Assert.Equal((expectedHeight, expectedWidth), new AspectResize(shortest, longest).OutputSize(height, width));

    /// <summary>
    /// Semantic scores at the mask resolution of the rebuilt graph, the client's label map, OneFormer's instances and panoptic segments on a non-square image
    /// (COCO: a 640 x 426 photo at 800 x 1201, padded inside Swin; Cityscapes: a 2048 x 1024 frame at 1024 x 2048). Also reports the label map agreement of the
    /// fixed square input that was used before #1863 (docs/model-support.md).
    /// </summary>
    /// <param name="name">The checkpoint folder.</param>
    /// <param name="suffix">The reference's file suffix.</param>
    /// <param name="queryBound">The bound of the raw per-query outputs (relative rms). On the 800 x 1216 crop the panoptic task token is ill-conditioned:
    /// transformers itself moves its class / mask logits by 2.6e-3 / 2.9e-3 under 1e-5 relative input noise (2.4e-2 under 1e-4), while the semantic and
    /// instance tokens on the same pixels stay below 1e-3.</param>
    /// <param name="clientChecks">Whether the client's outputs (label map, instances, panoptic segments) are checked, or only the graphs. The crop's semantic
    /// scores match to 5e-6 with torchvision's resize but move by 1.6e-2 with the importer's Pillow-style resize (#1883; label map 98.9 %), so only its graphs
    /// are checked until #1883 lands.</param>
    [Theory]
    [InlineData("oneformer-coco-swin-large", "-aspect", 1e-3, true)]
    [InlineData("oneformer-coco-swin-large", "-aspect32", 1e-2, false)]
    [InlineData("oneformer-cityscapes-swin-large", "-aspect", 1e-3, true)]
    public async Task OneFormerMatchesTransformersOnNonSquareImages(string name, string suffix, double queryBound, bool clientChecks)
    {
        string referencePath = Path.Combine(Model(name), $"sharplight-reference{suffix}.json");
        Assert.SkipUnless(File.Exists(referencePath) && Sharplight.Tests.ModelFiles.HasWeights(Model(name)), $"{name} with its non-square reference not available");

        var reference = JsonDocument.Parse(File.ReadAllText(referencePath)).RootElement;
        var image = PngCodec.Read(Path.Combine(Model(name), $"sharplight-sample{suffix}.png"));
        var backends = new List<(string, DeviceSlot)> { ("cpu", Env.Cpu()) };
        if (Env.Vulkan() is { } gpu)
        {
            backends.Add(("gpu", gpu));
        }

        foreach (var (backend, slot) in backends)
        {
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = Model(name), Devices = [slot] }, TestContext.Current.CancellationToken);
            var encoder = model.Description.Component(ModelComponentRoles.VisionEncoder);
            var aspect = AspectResize.Of(encoder);
            Assert.NotNull(aspect);
            var (height, width) = aspect.OutputSize(image.Height, image.Width);
            var scoresShape = Ints(reference.GetProperty("scores_shape"));
            Assert.Equal([(height + 3) / 4, (width + 3) / 4], scoresShape[1..]);

            var config = ImageProcessorConfig.FromJson(model.Description.Component(ModelComponentRoles.FeatureExtractor).Config[ImageProcessor.ComponentKey]);
            var torchvision = config with { ResizeReference = ImageResizeReference.Torchvision };
            using (var semantic = model.CompileComponent(ModelComponentRoles.VisionEncoder, WellKnown.SemanticSegmentGraph, null, AspectResize.Dimensions(height, width),
                TestContext.Current.CancellationToken))
            {
                var planes = AspectResize.Processor(torchvision, height, width).Process(image).Planes;
                var pixelSample = Floats(reference.GetProperty("pixel_sample"));
                float pixelError = pixelSample.Select((v, i) => Math.Abs(v - planes.Span[i])).Max();
                semantic.SetInput<float>(semantic.Graph.Inputs.First(v => v.Input!.Name == "pixels"), planes.Span);
                semantic.Run(new RunParameters());
                var all = new float[scoresShape.Aggregate(1, (a, v) => a * v)];
                semantic.GetOutput<float>(WellKnown.SemanticLogitsOutput, all);
                int stride = reference.GetProperty("scores_stride").GetInt32();
                var expected = Floats(reference.GetProperty("scores_sample"));
                var (abs, _, rms) = Env.Compare([.. Enumerable.Range(0, expected.Length).Select(i => all[i * stride])], expected);
                TestContext.Current.SendDiagnosticMessage($"{name}{suffix} {backend}: {height} x {width} semantic scores relative rms {rms:e2} (max abs {abs:e2}), first pixels max abs {pixelError:e2}");
                Assert.True(rms < 1e-3, $"{backend}: semantic scores relative rms {rms}");
            }

            var tasks = encoder.Config["taskInputs"];
            foreach (string task in new[] { "instance", "panoptic" })
            {
                CheckQueries(model, torchvision, image, height, width, reference.GetProperty("tasks").GetProperty(task), Ints(tasks.GetProperty(task)), $"{name}{suffix} {backend} {task}", queryBound);
            }

            var expectedLabels = Ints(reference.GetProperty("label_map"));
            var provider = new TaskClientProvider([.. Env.TaskFactories()]);
            using var segmenter = provider.Create<IUniversalSegmenter>(model);
            using (var result = await segmenter.SegmentAsync(image, null, TestContext.Current.CancellationToken))
            {
                double agreement = Agreement(expectedLabels, result.Labels.ToArray());
                double square = SquareAgreement(model, config, image, expectedLabels);
                TestContext.Current.SendDiagnosticMessage($"{name}{suffix} {backend}: label map agreement {agreement:p3} (fixed square input: {square:p3})");
                Assert.True(!clientChecks || agreement > 0.995, $"{backend}: label map agreement {agreement}");
            }

            if (!clientChecks)
            {
                continue;
            }

            var instances = await segmenter.DetectAsync(image, null, TestContext.Current.CancellationToken);
            var expectedInstances = reference.GetProperty("instances").EnumerateArray().OrderByDescending(e => e.GetProperty("score").GetSingle()).ToArray();
            TestContext.Current.SendDiagnosticMessage($"{name}{suffix} {backend}: instances {string.Join(", ", instances.Objects.Select(o => $"{o.Label} {o.Score:f3} ({o.Mask!.Area} px)"))}");
            Assert.Equal(expectedInstances.Length, instances.Objects.Count);
            for (int i = 0; i < expectedInstances.Length; i++)
            {
                Assert.Equal(expectedInstances[i].GetProperty("label_id").GetInt32(), instances.Objects[i].ClassIndex);
                Assert.True(Math.Abs(expectedInstances[i].GetProperty("score").GetSingle() - instances.Objects[i].Score) < 5e-3, $"{backend}: instance {i} score");
                int area = expectedInstances[i].GetProperty("area").GetInt32();
                // 3 %: low-score masks move with the client's Pillow-style resize (COCO's 0.596 microwave by 2 %).
                Assert.True(Math.Abs(area - instances.Objects[i].Mask!.Area) <= Math.Max(16, area * 3 / 100), $"{backend}: instance {i} area {instances.Objects[i].Mask!.Area} vs {area}");
            }

            var expectedPanoptic = reference.GetProperty("panoptic");
            var panoptic = await segmenter.SegmentPanopticAsync(image, new PanopticSegmentationOptions { FuseClasses = [] }, TestContext.Current.CancellationToken);
            var segments = expectedPanoptic.GetProperty("segments").EnumerateArray().ToArray();
            Assert.Equal(segments.Length, panoptic.Segments.Count);
            for (int i = 0; i < segments.Length; i++)
            {
                Assert.Equal(segments[i].GetProperty("label_id").GetInt32(), panoptic.Segments[i].ClassIndex);
                Assert.True(Math.Abs(segments[i].GetProperty("score").GetSingle() - panoptic.Segments[i].Score) < 2e-3, $"{backend}: segment {i} score");
            }

            double segmentAgreement = Agreement([.. Ints(expectedPanoptic.GetProperty("segmentation")).Select(v => Math.Max(0, v))], panoptic.SegmentIds.ToArray());
            TestContext.Current.SendDiagnosticMessage($"{name}{suffix} {backend}: panoptic segment map agreement {segmentAgreement:p3}");
            Assert.True(segmentAgreement > 0.995, $"{backend}: panoptic segment map agreement {segmentAgreement}");
        }
    }

    // The raw segment_queries outputs of the rebuilt graph (all class logits, every 7th mask logit).
    private static void CheckQueries(TaskModel model, ImageProcessorConfig config, RgbImage image, int height, int width, JsonElement reference, int[] task, string label, double bound)
    {
        using var compiled = model.CompileComponent(ModelComponentRoles.VisionEncoder, WellKnown.SegmentQueriesGraph, null, AspectResize.Dimensions(height, width),
            TestContext.Current.CancellationToken);
        compiled.SetInput<float>(compiled.Graph.Inputs.First(v => v.Input!.Name == "pixels"), AspectResize.Processor(config, height, width).Process(image).Planes.Span);
        compiled.SetInput<float>(compiled.Graph.Inputs.First(v => v.Input!.Name == "task"), task.Select(i => (float)i).ToArray());
        compiled.Run(new RunParameters());
        var expectedClasses = Floats(reference.GetProperty("class_logits"));
        var classes = new float[expectedClasses.Length];
        compiled.GetOutput<float>(WellKnown.LogitsOutput, classes);
        var maskShape = Ints(reference.GetProperty("mask_logits_shape"));
        Assert.Equal([(height + 3) / 4, (width + 3) / 4], maskShape[1..]);
        var masks = new float[maskShape.Aggregate(1, (a, v) => a * v)];
        compiled.GetOutput<float>(WellKnown.MaskLogitsOutput, masks);
        int stride = reference.GetProperty("mask_logits_stride").GetInt32();
        var expectedMasks = Floats(reference.GetProperty("mask_logits_sample"));
        var (classAbs, _, classRms) = Env.Compare(classes, expectedClasses);
        var (maskAbs, _, maskRms) = Env.Compare([.. Enumerable.Range(0, expectedMasks.Length).Select(i => masks[i * stride])], expectedMasks);
        TestContext.Current.SendDiagnosticMessage($"{label}: class logits relative rms {classRms:e2} (max abs {classAbs:e2}), mask logits {maskRms:e2} (max abs {maskAbs:e2})");
        Assert.True(classRms < bound, $"{label}: class logits relative rms {classRms}");
        Assert.True(maskRms < bound, $"{label}: mask logits relative rms {maskRms}");
    }

    // The label map agreement of the built square graph (the input before #1863): the image squeezed to the square, the scores resized back to the image size.
    private static double SquareAgreement(TaskModel model, ImageProcessorConfig config, RgbImage image, int[] expected)
    {
        using var semantic = model.CompileComponent(ModelComponentRoles.VisionEncoder, WellKnown.SemanticSegmentGraph, cancellationToken: TestContext.Current.CancellationToken);
        semantic.SetInput<float>(semantic.Graph.Inputs.First(v => v.Input!.Name == "pixels"), new ImageProcessor(config).Process(image).Planes.Span);
        semantic.Run(new RunParameters());
        var shape = semantic.Graph.Outputs[WellKnown.SemanticLogitsOutput].Shape;
        int classes = (int)shape[1].Fixed;
        int sh = (int)shape[2].Fixed;
        int sw = (int)shape[3].Fixed;
        var scores = new float[classes * sh * sw];
        semantic.GetOutput<float>(WellKnown.SemanticLogitsOutput, scores);
        var planes = new float[classes][];
        for (int c = 0; c < classes; c++)
        {
            planes[c] = new float[image.Width * image.Height];
            PlaneResampling.Bilinear(scores.AsSpan(c * sh * sw, sh * sw), sw, sh, image.Width, image.Height, planes[c]);
        }

        var labels = new int[image.Width * image.Height];
        for (int i = 0; i < labels.Length; i++)
        {
            int best = 0;
            for (int c = 1; c < classes; c++)
            {
                if (planes[c][i] > planes[best][i])
                {
                    best = c;
                }
            }

            labels[i] = best;
        }

        return Agreement(expected, labels);
    }

    private static int[] Ints(JsonElement e) => [.. e.EnumerateArray().Select(v => v.GetInt32())];

    private static float[] Floats(JsonElement e) => [.. e.EnumerateArray().Select(v => v.GetSingle())];

    private static double Agreement(int[] expected, int[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        int agree = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            agree += expected[i] == actual[i] ? 1 : 0;
        }

        return (double)agree / expected.Length;
    }
}
