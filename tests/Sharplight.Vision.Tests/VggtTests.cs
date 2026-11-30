using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.ThreeD;

namespace Sharplight.Vision.Tests;

/// <summary>
/// VGGT (<c>facebook/VGGT-1B</c> in <c>~/models/3d/VGGT-1B</c>) against the authors' code: <c>tools/vggt-reference.py</c> writes the preprocessed views, pose
/// encodings, depth and point maps with their confidences into <c>sharplight-reference/&lt;case&gt;/</c> (kitchen2 / kitchen4: two and four kitchen views,
/// crop mode, 518 x 350; fern3: three LLFF fern views, pad mode, 518 x 518), the input PNGs into <c>sharplight-reference/images/</c>. Skipped without them.
/// </summary>
public class VggtTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string ModelDir = Path.Combine(Home, "models/3d/VGGT-1B");
    private static readonly string ReferenceDir = Path.Combine(ModelDir, "sharplight-reference");

    private static bool Available => File.Exists(Path.Combine(ModelDir, "model.safetensors")) && File.Exists(Path.Combine(ReferenceDir, "kitchen2", "reference.json"));

    private static IEnumerable<(string Name, DeviceSlot Slot)> Backends()
    {
        if (Env.Vulkan() is { } gpu)
        {
            yield return ("gpu", gpu);
        }

        if (Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_VGGT_CPU") != "0")
        {
            yield return ("cpu", Env.Cpu());
        }
    }

    private sealed record Case(string Name, JsonElement Info, byte[][] Views, int Width, int Height)
    {
        public string Dir => Path.Combine(ReferenceDir, Name);

        public float[] Floats(string name) => Env.ReadFloats(Path.Combine(Dir, name + ".f32"));
    }

    private static Case Load(string name)
    {
        string dir = Path.Combine(ReferenceDir, name);
        var info = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "reference.json"))).RootElement;
        int views = info.GetProperty("views").GetInt32();
        int height = info.GetProperty("height").GetInt32();
        int width = info.GetProperty("width").GetInt32();
        var planes = Env.ReadFloats(Path.Combine(dir, "images.f32"));
        int pixels = width * height;
        var rgb = new byte[views][];
        for (int v = 0; v < views; v++)
        {
            rgb[v] = new byte[3 * pixels];
            for (int c = 0; c < 3; c++)
            {
                for (int i = 0; i < pixels; i++)
                {
                    rgb[v][(3 * i) + c] = (byte)Math.Clamp((int)MathF.Round(planes[((long)((v * 3) + c) * pixels) + i] * 255f), 0, 255);
                }
            }
        }

        return new Case(name, info, rgb, width, height);
    }

    [Fact]
    public void Preparation_MatchesLoadAndPreprocessImages()
    {
        if (!Available)
        {
            return;
        }

        foreach (var (name, fit) in new[] { ("kitchen4", ViewFit.Crop), ("fern3", ViewFit.Pad) })
        {
            var reference = Load(name);
            var inputs = reference.Info.GetProperty("images").EnumerateArray()
                .Select(f => PngCodec.Read(Path.Combine(ReferenceDir, "images", f.GetString()!))).ToArray();
            var (rgb, width, height) = MultiViewPreparation.Prepare(inputs, fit, 518, 14);
            Assert.Equal((reference.Width, reference.Height), (width, height));
            int differ = 0;
            int maxDiff = 0;
            for (int v = 0; v < rgb.Length; v++)
            {
                for (int i = 0; i < rgb[v].Length; i++)
                {
                    int diff = Math.Abs(rgb[v][i] - reference.Views[v][i]);
                    differ += diff > 0 ? 1 : 0;
                    maxDiff = Math.Max(maxDiff, diff);
                }
            }

            TestContext.Current.SendDiagnosticMessage($"VGGT {name} preparation: {differ} of {rgb.Length * rgb[0].Length} values differ, max {maxDiff}");
            Assert.True(maxDiff <= 1 && differ <= rgb.Length * rgb[0].Length / 1000, $"{name}: {differ} values differ (max {maxDiff})");
        }
    }

    [Fact]
    public void MatchesTheAuthorsNetwork()
    {
        if (!Available)
        {
            return;
        }

        string[] cases = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_VGGT_CASES")?.Split(',') ?? ["kitchen2", "kitchen4", "fern3"];
        foreach (var (backend, slot) in Backends())
        {
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = ModelDir, Devices = [slot] });
            Assert.Equal("3d-generation", model.Description.Kind);
            using var generator = new TaskClientProvider([.. Env.TaskFactories()]).Create<ISceneReconstructor>(model);
            Assert.True(generator.Capabilities.MaxImages > 4);
            Assert.Equal(MeshOutputKind.PointCloud, generator.Capabilities.Output);
            var client = Assert.IsType<MultiViewReconstructionClient>(generator);
            foreach (string name in cases)
            {
                var c = Load(name);
                Check(backend, c, client.Reconstruct(c.Views, c.Width, c.Height, ReconstructionPointSource.DepthAndCameras, 50f));
            }

            // The last case again, compiled: the time of one reconstruction.
            var last = Load(cases[^1]);
            var stopwatch = System.Diagnostics.Stopwatch.StartNew();
            client.Reconstruct(last.Views, last.Width, last.Height, ReconstructionPointSource.DepthAndCameras, 50f);
            TestContext.Current.SendDiagnosticMessage($"VGGT {backend} {last.Name}: {stopwatch.ElapsedMilliseconds} ms per reconstruction (compiled)");
        }
    }

    private static void Check(string backend, Case c, SceneReconstruction result)
    {
        int views = c.Views.Length;
        int pixels = c.Width * c.Height;
        var pose = c.Floats("pose_enc");
        var extrinsic = c.Floats("extrinsic");
        var intrinsic = c.Floats("intrinsic");
        var depth = c.Floats("depth");
        var depthConf = c.Floats("depth_conf");
        var points = c.Floats("world_points");
        var pointsConf = c.Floats("world_points_conf");
        float[] Gather(Func<ReconstructedView, float[]> pick) => [.. result.Views.SelectMany(pick)];
        var ourPose = Gather(v => v.Camera.PoseEncoding);
        var ourExtrinsic = Gather(v => v.Camera.Extrinsic);
        double maxPose = ourPose.Zip(pose).Max(p => Math.Abs(p.First - p.Second));
        double maxExtrinsic = ourExtrinsic.Zip(extrinsic).Max(p => Math.Abs(p.First - p.Second));
        double maxFocal = result.Views.Select((v, i) => Math.Max(Math.Abs(v.Camera.FocalX - intrinsic[9 * i]) / intrinsic[9 * i],
            Math.Abs(v.Camera.FocalY - intrinsic[(9 * i) + 4]) / intrinsic[(9 * i) + 4])).Max();
        var (_, _, depthRms) = Env.Compare(Gather(v => v.Depth), depth);
        var (_, _, depthConfRms) = Env.Compare(Gather(v => v.DepthConfidence), depthConf);
        var (_, _, pointsRms) = Env.Compare(Gather(v => v.WorldPoints), points);
        var (_, _, pointsConfRms) = Env.Compare(Gather(v => v.PointConfidence), pointsConf);
        TestContext.Current.SendDiagnosticMessage(
            $"VGGT {backend} {c.Name} ({views} x {c.Width}x{c.Height}): pose max abs {maxPose:g3}, extrinsic max abs {maxExtrinsic:g3}, focal max rel {maxFocal:g3}; " +
            $"rel rms depth {depthRms:g3}, depth conf {depthConfRms:g3}, points {pointsRms:g3}, point conf {pointsConfRms:g3}; cloud {result.PointCloud.VertexCount} points");
        Assert.Equal(views, result.Views.Count);
        Assert.True(maxPose < 5e-3, $"{backend} {c.Name}: pose encoding max abs {maxPose}");
        Assert.True(maxExtrinsic < 5e-3, $"{backend} {c.Name}: extrinsic max abs {maxExtrinsic}");
        Assert.True(maxFocal < 5e-3, $"{backend} {c.Name}: focal max rel {maxFocal}");
        Assert.True(depthRms < 5e-3, $"{backend} {c.Name}: depth rel rms {depthRms}");
        Assert.True(pointsRms < 5e-3, $"{backend} {c.Name}: world points rel rms {pointsRms}");
        Assert.True(depthConfRms < 2e-2, $"{backend} {c.Name}: depth confidence rel rms {depthConfRms}");
        Assert.True(pointsConfRms < 2e-2, $"{backend} {c.Name}: point confidence rel rms {pointsConfRms}");
        // The default cloud keeps the upper half of the depth confidences.
        Assert.InRange(result.PointCloud.VertexCount, (views * pixels / 2) - views, (views * pixels / 2) + views + 1);
        Assert.Equal(MeshOutputKind.PointCloud, result.PointCloud.Kind);
        Assert.Equal(3 * result.PointCloud.VertexCount, result.PointCloud.Colors.Length);
    }

    [Fact]
    public async Task Package_RoundTrips_AndReconstructsFromPhotos()
    {
        if (!Available)
        {
            return;
        }

        var c = Load("kitchen2");
        string dir = Path.Combine(Path.GetTempPath(), "sl-vggt-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string package = Path.Combine(dir, "vggt.slm");
            TestHost.Converter.Convert(ModelDir, package);
            var slot = Env.Vulkan() ?? Env.Cpu();
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = package, Devices = [slot] });
            Assert.Equal("3d-generation", model.Description.Kind);
            using var generator = new TaskClientProvider([.. Env.TaskFactories()]).Create<IMeshGenerator>(model);
            var reconstructor = Assert.IsAssignableFrom<ISceneReconstructor>(generator);
            var client = Assert.IsType<MultiViewReconstructionClient>(generator);
            Check("package", c, client.Reconstruct(c.Views, c.Width, c.Height, ReconstructionPointSource.DepthAndCameras, 50f));

            // From the PNGs through the public API: the same views, the point map branch, every pixel kept.
            var photos = c.Info.GetProperty("images").EnumerateArray().Select(f => PngCodec.Read(Path.Combine(ReferenceDir, "images", f.GetString()!))).ToArray();
            var progress = new List<double>();
            var scene = await reconstructor.ReconstructAsync(new MeshGenerationRequest { Images = photos },
                new MeshGenerationOptions { PointSource = ReconstructionPointSource.PointMap, ConfidencePercentile = 0 }, new SyncProgress(progress.Add),
                TestContext.Current.CancellationToken);
            Assert.Equal(2 * c.Width * c.Height, scene.PointCloud.VertexCount);
            Assert.Equal(1.0, progress[^1]);
            var (_, _, rms) = Env.Compare([.. scene.Views.SelectMany(v => v.WorldPoints)], c.Floats("world_points"));
            Assert.True(rms < 1e-2, $"photos: world points rel rms {rms}");
            // The first camera is the world frame: identity rotation, zero translation.
            var first = scene.Views[0].Camera;
            Assert.True(first.Center.Length() < 1e-2f, $"first camera centre {first.Center}");

            var mesh = await generator.GenerateAsync(new MeshGenerationRequest { Images = photos }, null, null, TestContext.Current.CancellationToken);
            Assert.Equal(MeshOutputKind.PointCloud, mesh.Kind);
            string ply = Path.Combine(dir, "cloud.ply");
            File.WriteAllBytes(ply, MeshFiles.ToPly(mesh));
            var back = MeshFiles.ReadPly(File.ReadAllBytes(ply));
            Assert.Equal(mesh.VertexCount, back.VertexCount);
            await Assert.ThrowsAsync<ArgumentException>(() => generator.GenerateAsync(new MeshGenerationRequest(), null, null, TestContext.Current.CancellationToken));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private sealed class SyncProgress(Action<double> report) : IProgress<double>
    {
        public void Report(double value) => report(value);
    }
}
