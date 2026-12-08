using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Mask2Former's instance and panoptic outputs (<see cref="IUniversalSegmenter"/>, #723) against transformers: <c>tools/vision-reference.py</c> writes the
/// <c>segment_queries</c> outputs (class logits, a sample of the mask logits) and <c>post_process_instance_segmentation</c> /
/// <c>post_process_panoptic_segmentation</c> at the image size (384 x 384, the processor's size, so both sides see the same pixels) next to the checkpoint.
/// Skipped when the checkpoint or its reference is not present.
/// </summary>
public class UniversalSegmenterTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    private static string Model(string name) => Path.Combine(Home, "models/vision", name);

    private static bool Available(string name) => File.Exists(Path.Combine(Model(name), "sharplight-reference.json"));

    /// <summary>The host post-processing on hand-made outputs: instance boxes and masks, the panoptic overlap rule and transformers' id reuse of fused classes.</summary>
    [Fact]
    public void PostProcessingFollowsTransformers()
    {
        // 3 queries, 2 classes (+ null), 2x2 mask logits resampled to a 4x4 input.
        float[] classes =
        [
            5, 0, 0, // query 0: class 0
            0, 5, 0, // query 1: class 1
            5, 0, 0, // query 2: class 0 again
        ];
        float[] masks =
        [
            9, -9, -9, -9, // query 0: top left
            -9, -9, 9, 9, // query 1: bottom row
            -9, 9, -9, -9, // query 2: top right
        ];
        var outputs = new Mask2FormerPostProcessing.QueryOutputs(3, 2, classes, masks, 2, 2, 4);
        var instances = Mask2FormerPostProcessing.Instances(outputs, 8, 8, new ObjectDetectionOptions(), ["a", "b"]);
        Assert.Equal(3, instances.Objects.Count);
        var bottom = instances.Objects.Single(o => o.ClassIndex == 1);
        Assert.Equal(new BoundingBox(0, 4, 8, 8), bottom.Box);
        Assert.Equal(32, bottom.Mask!.Area);
        Assert.Equal("b", bottom.Label);

        var panoptic = Mask2FormerPostProcessing.Panoptic(outputs, 4, 4, new PanopticSegmentationOptions(), ["a", "b"]);
        Assert.Equal([1, 2, 3], panoptic.Segments.Select(s => s.Id));
        Assert.Equal(16, panoptic.Segments.Sum(s => s.Area));

        // Fusing class 0: queries 0 and 2 share id 1; the next new id continues from the last one assigned, as in compute_segments.
        var fused = Mask2FormerPostProcessing.Panoptic(outputs, 4, 4, new PanopticSegmentationOptions { FuseClasses = [0] }, ["a", "b"]);
        Assert.Equal([(1, 0, true), (2, 1, false), (1, 0, true)], fused.Segments.Select(s => (s.Id, s.ClassIndex, s.WasFused)));
        Assert.Equal(8, fused.Segments[0].Area);
        Assert.Equal(255, fused.Mask(1).Span[0]);
    }

    [Theory]
    [InlineData("mask2former-swin-tiny-coco-instance")]
    [InlineData("mask2former-swin-tiny-coco-panoptic")]
    [InlineData("mask2former-swin-large-coco-instance")]
    [InlineData("mask2former-swin-large-coco-panoptic")]
    [InlineData("tiny-mask2former-resnet-bottleneck")]
    [InlineData("tiny-mask2former-resnet-basic")]
    [InlineData("tiny-mask2former-dinat")]
    public async Task Mask2FormerInstancesAndPanopticMatchTransformers(string name)
    {
        if (!Available(name))
        {
            return;
        }

        var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(Model(name), "sharplight-reference.json"))).RootElement;
        var image = PngCodec.Read(Path.Combine(Model(name), "sharplight-sample.png"));
        var backends = new List<(string, DeviceSlot)> { ("cpu", Env.Cpu()) };
        if (Env.Vulkan() is { } gpu)
        {
            backends.Add(("gpu", gpu));
        }

        foreach (var (backend, slot) in backends)
        {
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = Model(name), Devices = [slot] }, TestContext.Current.CancellationToken);
            var provider = new TaskClientProvider([.. Env.TaskFactories()]);
            using var segmenter = provider.Create<IUniversalSegmenter>(model);
            CheckQueries(model, image, reference, backend);

            var instances = await segmenter.DetectAsync(image, null, TestContext.Current.CancellationToken);
            var expected = reference.GetProperty("instances").EnumerateArray()
                .Select(e => (Label: e.GetProperty("label_id").GetInt32(), Score: e.GetProperty("score").GetSingle(), Area: e.GetProperty("area").GetInt32()))
                .OrderByDescending(e => e.Score).ToArray();
            TestContext.Current.SendDiagnosticMessage($"{name} {backend}: instances {string.Join(", ", instances.Objects.Select(o => $"{o.Label} {o.Score:f3} ({o.Mask!.Area} px)"))}");
            Assert.Equal(expected.Length, instances.Objects.Count);
            for (int i = 0; i < expected.Length; i++)
            {
                var found = instances.Objects[i];
                Assert.Equal(expected[i].Label, found.ClassIndex);
                Assert.True(Math.Abs(expected[i].Score - found.Score) < 2e-3, $"{backend}: instance {i} score {found.Score} vs {expected[i].Score}");
                Assert.True(Math.Abs(expected[i].Area - found.Mask!.Area) <= Math.Max(4, expected[i].Area / 200), $"{backend}: instance {i} area {found.Mask.Area} vs {expected[i].Area}");
            }

            // The detector view of the same client.
            using var detector = provider.Create<IObjectDetector>(model);
            Assert.Equal(expected.Length, (await detector.DetectAsync(image, null, TestContext.Current.CancellationToken)).Objects.Count);

            foreach (string key in new[] { "panoptic", "panoptic_fused" })
            {
                var expectedPanoptic = reference.GetProperty(key);
                var fuse = expectedPanoptic.GetProperty("fuse").EnumerateArray().Select(v => v.GetInt32()).ToHashSet();
                var result = await segmenter.SegmentPanopticAsync(image, new PanopticSegmentationOptions { FuseClasses = fuse }, TestContext.Current.CancellationToken);
                var segments = expectedPanoptic.GetProperty("segments").EnumerateArray().ToArray();
                TestContext.Current.SendDiagnosticMessage($"{name} {backend} {key}: {string.Join(", ", result.Segments.Select(s => $"{s.Id}:{s.Label} {s.Score:f3} ({s.Area} px)"))}");
                Assert.Equal(segments.Length, result.Segments.Count);
                for (int i = 0; i < segments.Length; i++)
                {
                    Assert.Equal(segments[i].GetProperty("id").GetInt32(), result.Segments[i].Id);
                    Assert.Equal(segments[i].GetProperty("label_id").GetInt32(), result.Segments[i].ClassIndex);
                    Assert.Equal(segments[i].GetProperty("was_fused").GetBoolean(), result.Segments[i].WasFused);
                    Assert.True(Math.Abs(segments[i].GetProperty("score").GetSingle() - result.Segments[i].Score) < 2e-3, $"{backend} {key}: segment {i} score");
                }

                var map = expectedPanoptic.GetProperty("segmentation").EnumerateArray().Select(v => Math.Max(0, v.GetInt32())).ToArray();
                Assert.Equal(map.Length, result.SegmentIds.Length);
                int agree = 0;
                for (int i = 0; i < map.Length; i++)
                {
                    agree += map[i] == result.SegmentIds.Span[i] ? 1 : 0;
                }

                double agreement = (double)agree / map.Length;
                TestContext.Current.SendDiagnosticMessage($"{name} {backend} {key}: segment map agreement {agreement:p3}");
                Assert.True(agreement > 0.998, $"{backend} {key}: segment map agreement {agreement}");
            }
        }
    }

    /// <summary>
    /// OneFormer (#970; on DiNAT-L #971, 640 px, reference from transformers 4.46 + NATTEN 0.17; the Swin-L releases #1047: ADE20K 640, COCO 800, Cityscapes 1024 px)
    /// against transformers on a square image at the processor's shortest edge (512 px for Swin-T), so both sides see the same pixels: the task token ids computed at import, the semantic scores at the mask
    /// resolution and the label map, the per-query outputs with the instance and panoptic task tokens, and OneFormer's instance (non-overlapping segments)
    /// and panoptic post-processing, from the folder and from an .slm. <c>tools/vision-reference.py</c> writes the reference next to the checkpoint.
    /// <paramref name="queryBound"/> bounds the raw per-query outputs (relative rms). Cityscapes Swin-L at 1024 px is ill-conditioned there: the masked attention's
    /// 0.5 threshold amplifies input noise, and transformers itself moves by 0.8-1.8e-2 (class logits, instance task) when the pixels get a 1e-5 relative
    /// perturbation (#1047) — the CPU lands at 1.8e-2, the GPU at 1e-6. Its post-processed outputs (instances, panoptic, label map) keep the strict bounds.
    /// </summary>
    [Theory]
    [InlineData("oneformer-ade20k-swin-tiny", false, 1e-3)]
    [InlineData("oneformer-ade20k-swin-tiny", true, 1e-3)]
    [InlineData("oneformer-ade20k-dinat-large", false, 1e-3)]
    [InlineData("oneformer-ade20k-swin-large", false, 1e-3)]
    [InlineData("oneformer-coco-swin-large", false, 1e-3)]
    [InlineData("oneformer-cityscapes-swin-large", false, 5e-2)]
    public async Task OneFormerMatchesTransformers(string name, bool package, double queryBound)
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
            await CheckOneFormer(name, path, queryBound);
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
        }
    }

    private static async Task CheckOneFormer(string name, string path, double queryBound)
    {

        var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(Model(name), "sharplight-reference.json"))).RootElement;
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
            var tasks = model.Description.Component(Models.ModelComponentRoles.VisionEncoder).Config["taskInputs"];
            foreach (string task in new[] { "semantic", "instance", "panoptic" })
            {
                Assert.Equal(Ints(reference.GetProperty("tasks").GetProperty(task).GetProperty("task_inputs")), Ints(tasks.GetProperty(task)));
            }

            var provider = new TaskClientProvider([.. Env.TaskFactories()]);
            using var segmenter = provider.Create<IUniversalSegmenter>(model);

            // Semantic: the graph's scores at the mask resolution, the client's label map at the image size.
            var extractor = model.Description.Component(Models.ModelComponentRoles.FeatureExtractor);
            var pixels = new ImageProcessor(ImageProcessorConfig.FromJson(extractor.Config[ImageProcessor.ComponentKey])).Process(image).Planes;
            using (var semantic = model.CompileComponent(Models.ModelComponentRoles.VisionEncoder, Models.WellKnown.SemanticSegmentGraph))
            {
                semantic.SetInput<float>(semantic.Graph.Inputs.First(v => v.Input!.Name == "pixels"), pixels.Span);
                semantic.Run(new RunParameters());
                var all = new float[reference.GetProperty("scores_shape").EnumerateArray().Aggregate(1, (a, v) => a * v.GetInt32())];
                semantic.GetOutput<float>(Models.WellKnown.SemanticLogitsOutput, all);
                int stride = reference.GetProperty("scores_stride").GetInt32();
                var expected = Floats(reference.GetProperty("scores_sample"));
                var (abs, _, rms) = Env.Compare([.. Enumerable.Range(0, expected.Length).Select(i => all[i * stride])], expected);
                TestContext.Current.SendDiagnosticMessage($"{name} {backend}: semantic scores relative rms {rms:e2} (max abs {abs:e2})");
                Assert.True(rms < 1e-3, $"{backend}: semantic scores relative rms {rms}");
            }

            var labels = (await segmenter.SegmentAsync(image, null, TestContext.Current.CancellationToken)).Labels;
            double labelAgreement = Agreement(Ints(reference.GetProperty("label_map")), labels.ToArray());
            TestContext.Current.SendDiagnosticMessage($"{name} {backend}: label map agreement {labelAgreement:p3}");
            Assert.True(labelAgreement > 0.995, $"{backend}: label map agreement {labelAgreement}");

            foreach (string task in new[] { "instance", "panoptic" })
            {
                CheckQueries(model, image, reference.GetProperty("tasks").GetProperty(task), $"{backend} {task}", Ints(tasks.GetProperty(task)), queryBound);
            }

            // Instances: OneFormer's segments, in order.
            var instances = await segmenter.DetectAsync(image, null, TestContext.Current.CancellationToken);
            var expectedInstances = reference.GetProperty("instances").EnumerateArray().ToArray();
            TestContext.Current.SendDiagnosticMessage($"{name} {backend}: instances {string.Join(", ", instances.Objects.Select(o => $"{o.Label} {o.Score:f3} ({o.Mask!.Area} px)"))}");
            Assert.Equal(expectedInstances.Length, instances.Objects.Count);
            var bySegment = expectedInstances.OrderByDescending(e => e.GetProperty("score").GetSingle()).ToArray();
            for (int i = 0; i < bySegment.Length; i++)
            {
                var found = instances.Objects[i];
                Assert.Equal(bySegment[i].GetProperty("label_id").GetInt32(), found.ClassIndex);
                Assert.True(Math.Abs(bySegment[i].GetProperty("score").GetSingle() - found.Score) < 2e-3, $"{backend}: instance {i} score {found.Score}");
                int area = bySegment[i].GetProperty("area").GetInt32();
                Assert.True(Math.Abs(area - found.Mask!.Area) <= Math.Max(16, area / 100), $"{backend}: instance {i} area {found.Mask.Area} vs {area}");
            }

            foreach (string key in new[] { "panoptic", "panoptic_fused" })
            {
                var expectedPanoptic = reference.GetProperty(key);
                var fuse = Ints(expectedPanoptic.GetProperty("fuse")).ToHashSet();
                var result = await segmenter.SegmentPanopticAsync(image, new PanopticSegmentationOptions { FuseClasses = fuse }, TestContext.Current.CancellationToken);
                var segments = expectedPanoptic.GetProperty("segments").EnumerateArray().ToArray();
                TestContext.Current.SendDiagnosticMessage($"{name} {backend} {key}: {string.Join(", ", result.Segments.Select(s => $"{s.Id}:{s.Label} {s.Score:f3} ({s.Area} px)"))}");
                Assert.Equal(segments.Length, result.Segments.Count);
                for (int i = 0; i < segments.Length; i++)
                {
                    Assert.Equal(segments[i].GetProperty("id").GetInt32(), result.Segments[i].Id);
                    Assert.Equal(segments[i].GetProperty("label_id").GetInt32(), result.Segments[i].ClassIndex);
                    Assert.Equal(segments[i].GetProperty("was_fused").GetBoolean(), result.Segments[i].WasFused);
                    Assert.True(Math.Abs(segments[i].GetProperty("score").GetSingle() - result.Segments[i].Score) < 2e-3, $"{backend} {key}: segment {i} score");
                }

                double agreement = Agreement([.. Ints(expectedPanoptic.GetProperty("segmentation")).Select(v => Math.Max(0, v))], result.SegmentIds.ToArray());
                TestContext.Current.SendDiagnosticMessage($"{name} {backend} {key}: segment map agreement {agreement:p3}");
                Assert.True(agreement > 0.995, $"{backend} {key}: segment map agreement {agreement}");
            }
        }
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

    // The raw segment_queries outputs: all class logits, every 7th mask logit.
    private static void CheckQueries(TaskModel model, RgbImage image, JsonElement reference, string backend, int[]? task = null, double bound = 1e-3)
    {
        var extractor = model.Description.Component(Models.ModelComponentRoles.FeatureExtractor);
        var processor = new ImageProcessor(ImageProcessorConfig.FromJson(extractor.Config[ImageProcessor.ComponentKey]));
        using var compiled = model.CompileComponent(Models.ModelComponentRoles.VisionEncoder, Models.WellKnown.SegmentQueriesGraph);
        compiled.SetInput<float>(compiled.Graph.Inputs.First(v => v.Input!.Name == "pixels"), processor.Process(image).Planes.Span);
        if (task is not null)
        {
            compiled.SetInput<float>(compiled.Graph.Inputs.First(v => v.Input!.Name == "task"), task.Select(i => (float)i).ToArray());
        }

        compiled.Run(new RunParameters());
        var expectedClasses = reference.GetProperty("class_logits").EnumerateArray().Select(v => v.GetSingle()).ToArray();
        var classes = new float[expectedClasses.Length];
        compiled.GetOutput<float>(Models.WellKnown.LogitsOutput, classes);
        int stride = reference.GetProperty("mask_logits_stride").GetInt32();
        var expectedMasks = reference.GetProperty("mask_logits_sample").EnumerateArray().Select(v => v.GetSingle()).ToArray();
        var masks = new float[reference.GetProperty("mask_logits_shape").EnumerateArray().Aggregate(1, (a, v) => a * v.GetInt32())];
        compiled.GetOutput<float>(Models.WellKnown.MaskLogitsOutput, masks);
        var sampled = Enumerable.Range(0, expectedMasks.Length).Select(i => masks[i * stride]).ToArray();
        var (classAbs, _, classRms) = Env.Compare(classes, expectedClasses);
        var (maskAbs, _, maskRms) = Env.Compare(sampled, expectedMasks);
        TestContext.Current.SendDiagnosticMessage($"{backend}: class logits relative rms {classRms:e2} (max abs {classAbs:e2}), mask logits {maskRms:e2} (max abs {maskAbs:e2})");
        Assert.True(classRms < bound, $"{backend}: class logits relative rms {classRms}");
        Assert.True(maskRms < bound, $"{backend}: mask logits relative rms {maskRms}");
    }
}
