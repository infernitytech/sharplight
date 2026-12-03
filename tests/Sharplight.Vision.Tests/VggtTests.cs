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
/// The <c>-track</c> cases (#448) add the tracking head (<c>--queries</c>: 60 points on kitchen2, 5 on fern3, 3 on kitchen4).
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
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = ModelDir, Devices = [slot] }, TestContext.Current.CancellationToken);
            Assert.Equal("3d-generation", model.Description.Kind);
            using var generator = new TaskClientProvider([.. Env.TaskFactories()]).Create<ISceneReconstructor>(model);
            Assert.True(generator.Capabilities.MaxImages > 4);
            Assert.Equal(MeshOutputKind.PointCloud, generator.Capabilities.Output);
            var client = Assert.IsType<MultiViewReconstructionClient>(generator);
            foreach (string name in cases)
            {
                var c = Load(name);
                Check(backend, c, client.Reconstruct(c.Views, c.Width, c.Height, ReconstructionPointSource.DepthAndCameras, 50f, cancellationToken: TestContext.Current.CancellationToken));
            }

            // The last case again, compiled: the time of one reconstruction.
            var last = Load(cases[^1]);
            var stopwatch = System.Diagnostics.Stopwatch.StartNew();
            client.Reconstruct(last.Views, last.Width, last.Height, ReconstructionPointSource.DepthAndCameras, 50f, TestContext.Current.CancellationToken);
            TestContext.Current.SendDiagnosticMessage($"VGGT {backend} {last.Name}: {stopwatch.ElapsedMilliseconds} ms per reconstruction (compiled)");
        }
    }

    private static MeshGenerationRequest RequestOf(IEnumerable<RgbImage> photos) => new() { Views = [.. photos.Select(p => new MeshGenerationView(p))] };

    private static void Check(string backend, Case c, SceneReconstructionResult result)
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
        float[] Gather(Func<ReconstructedView, ReadOnlyMemory<float>> pick) => [.. result.Views.SelectMany(v => pick(v).ToArray())];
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
            TestHost.Packages.Convert(ModelDir, package, cancellationToken: TestContext.Current.CancellationToken);
            var slot = Env.Vulkan() ?? Env.Cpu();
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = package, Devices = [slot] }, TestContext.Current.CancellationToken);
            Assert.Equal("3d-generation", model.Description.Kind);
            using var generator = new TaskClientProvider([.. Env.TaskFactories()]).Create<IMeshGenerator>(model);
            var reconstructor = Assert.IsAssignableFrom<ISceneReconstructor>(generator);
            var client = Assert.IsType<MultiViewReconstructionClient>(generator);
            Check("package", c, client.Reconstruct(c.Views, c.Width, c.Height, ReconstructionPointSource.DepthAndCameras, 50f, cancellationToken: TestContext.Current.CancellationToken));

            // From the PNGs through the public API: the same views, the point map branch, every pixel kept.
            var photos = c.Info.GetProperty("images").EnumerateArray().Select(f => PngCodec.Read(Path.Combine(ReferenceDir, "images", f.GetString()!))).ToArray();
            var progress = new List<double>();
            var scene = await reconstructor.ReconstructAsync(RequestOf(photos),
                new SceneReconstructionOptions { PointSource = ReconstructionPointSource.PointMap, ConfidencePercentile = 0 }, new SyncProgress(progress.Add),
                TestContext.Current.CancellationToken);
            Assert.Equal(2 * c.Width * c.Height, scene.PointCloud.VertexCount);
            Assert.Equal(1.0, progress[^1]);
            var (_, _, rms) = Env.Compare([.. scene.Views.SelectMany(v => v.WorldPoints.ToArray())], c.Floats("world_points"));
            Assert.True(rms < 1e-2, $"photos: world points rel rms {rms}");
            // The first camera is the world frame: identity rotation, zero translation.
            var first = scene.Views[0].Camera;
            Assert.True(first.Center.Length() < 1e-2f, $"first camera centre {first.Center}");

            var mesh = (await generator.GenerateAsync(RequestOf(photos), null, null, TestContext.Current.CancellationToken)).Mesh;
            Assert.Equal(MeshOutputKind.PointCloud, mesh.Kind);
            string ply = Path.Combine(dir, "cloud.ply");
            using (var file = File.Create(ply))
            {
                MeshFiles.WritePly(mesh, file);
            }

            var back = MeshFiles.ReadPly(File.ReadAllBytes(ply));
            Assert.Equal(mesh.VertexCount, back.VertexCount);
            await Assert.ThrowsAsync<ArgumentException>(() => generator.GenerateAsync(new MeshGenerationRequest(), null, null, TestContext.Current.CancellationToken));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public async Task Tracks_MatchTheAuthorsTrackHead()
    {
        if (!Available || !File.Exists(Path.Combine(ReferenceDir, "kitchen2-track", "reference.json")))
        {
            return;
        }

        string[] cases = ["kitchen2-track", "fern3-track", "kitchen4-track"];
        bool first = true;
        foreach (var (backend, slot) in Backends())
        {
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = ModelDir, Devices = [slot] }, TestContext.Current.CancellationToken);
            using var generator = new TaskClientProvider([.. Env.TaskFactories()]).Create<ISceneReconstructor>(model);
            Assert.Equal(VggtTrackQueries, generator.Capabilities.MaxTrackQueries);
            var client = Assert.IsType<MultiViewReconstructionClient>(generator);
            foreach (string name in cases)
            {
                var c = Load(name);
                var q = c.Floats("query_points");
                var queries = Enumerable.Range(0, q.Length / 2).Select(i => new System.Numerics.Vector2(q[2 * i], q[(2 * i) + 1])).ToArray();
                var (_, _, _, features) = client.Run(c.Views, c.Width, c.Height, tracking: true, TestContext.Current.CancellationToken);
                var (_, _, featureRms) = Env.Compare(features!, c.Floats("track_features"));
                var scene = client.Reconstruct(c.Views, c.Width, c.Height, ReconstructionPointSource.DepthAndCameras, 50f, queries, null,
                    TestContext.Current.CancellationToken);
                CheckTracks(backend, c, scene, queries.Length, featureRms);
            }

            if (first)
            {
                // Through the public API from the PNGs: queries in the first photo's pixels come back in each view's photo pixels.
                first = false;
                var c = Load("kitchen2-track");
                var photos = c.Info.GetProperty("images").EnumerateArray().Select(f => PngCodec.Read(Path.Combine(ReferenceDir, "images", f.GetString()!))).ToArray();
                var (_, _, _, frames) = MultiViewPreparation.PrepareWithFrames(photos, ViewFit.Crop, 518, 14);
                var q = c.Floats("query_points");
                var queries = Enumerable.Range(0, q.Length / 2).Select(i => frames[0].ToImage(new(q[2 * i], q[(2 * i) + 1]))).ToArray();
                var request = RequestOf(photos) with { TrackQueries = queries };
                var scene = await generator.ReconstructAsync(request, null, null, TestContext.Current.CancellationToken);

                // Again, compiled: the time of a reconstruction with tracks.
                var stopwatch = System.Diagnostics.Stopwatch.StartNew();
                await generator.ReconstructAsync(request, null, null, TestContext.Current.CancellationToken);
                TestContext.Current.SendDiagnosticMessage($"VGGT {backend} kitchen2 photos with {queries.Length} tracks: {stopwatch.ElapsedMilliseconds} ms (compiled)");
                Assert.NotNull(scene.Tracks);
                Assert.Equal(photos.Length, scene.Tracks!.Count);
                var track = c.Floats("track");
                for (int i = 0; i < queries.Length; i++)
                {
                    var back = scene.Tracks[0].ImagePositions.Span[i];
                    Assert.True((back - queries[i]).Length() < 1e-3f, $"query {i}: {queries[i]} came back as {back}");
                }

                float maxError = 0;
                var conf = c.Floats("conf");
                for (int v = 0; v < photos.Length; v++)
                {
                    for (int i = 0; i < queries.Length; i++)
                    {
                        var p = scene.Tracks[v].Positions.Span[i];
                        var expected = new System.Numerics.Vector2(track[2 * ((v * queries.Length) + i)], track[(2 * ((v * queries.Length) + i)) + 1]);
                        if (conf[(v * queries.Length) + i] > 0.3f)
                        {
                            maxError = Math.Max(maxError, (p - expected).Length());
                        }

                        var image = scene.Tracks[v].ImagePositions.Span[i];
                        Assert.True((frames[v].ToPrepared(image) - p).Length() < 1e-2f);
                    }
                }

                TestContext.Current.SendDiagnosticMessage($"VGGT {backend} tracks from photos: confident points max error {maxError:g3} px");
                Assert.True(maxError < 1f, $"photos: confident track max error {maxError} px");
            }
        }
    }

    private const int VggtTrackQueries = Architectures.VggtAdapter.MaxTrackQueries;

    private static void CheckTracks(string backend, Case c, SceneReconstructionResult scene, int queries, double featureRms)
    {
        int views = c.Views.Length;
        var track = c.Floats("track");
        var vis = c.Floats("vis");
        var conf = c.Floats("conf");
        Assert.NotNull(scene.Tracks);
        Assert.Equal(views, scene.Tracks!.Count);
        float maxConfidentError = 0;
        float maxError = 0;
        float maxVis = 0;
        float maxConf = 0;
        var errors = new List<float>();
        for (int v = 0; v < views; v++)
        {
            var t = scene.Tracks[v];
            for (int i = 0; i < queries; i++)
            {
                int k = (v * queries) + i;
                float error = (t.Positions.Span[i] - new System.Numerics.Vector2(track[2 * k], track[(2 * k) + 1])).Length();
                if (v > 0)
                {
                    errors.Add(error);
                }

                maxError = Math.Max(maxError, error);
                if (conf[k] > 0.3f)
                {
                    maxConfidentError = Math.Max(maxConfidentError, error);
                }

                maxVis = Math.Max(maxVis, Math.Abs(t.Visibility.Span[i] - vis[k]));
                maxConf = Math.Max(maxConf, Math.Abs(t.Confidence.Span[i] - conf[k]));
            }
        }

        // The tracker is chaotic where its confidence is low: the authors' own code moves such tracks by up to 16 px between its GPU run (the reference)
        // and a CPU run on the same feature maps, and by ~0.07 px at confidence 0.5. So confident tracks are bounded tightly, the others by the median.
        errors.Sort();
        float median = errors[errors.Count / 2];
        TestContext.Current.SendDiagnosticMessage(
            $"VGGT {backend} {c.Name} ({views} views, {queries} queries): track features rel rms {featureRms:g3}; later views' track error median {median:g3} px, " +
            $"max {maxError:g3} px (confidence > 0.3: {maxConfidentError:g3} px); visibility max abs {maxVis:g3}, confidence max abs {maxConf:g3}");
        Assert.True(featureRms < 5e-3, $"{backend} {c.Name}: track features rel rms {featureRms}");
        Assert.True(median < 1f, $"{backend} {c.Name}: median track error {median} px");
        Assert.True(maxConfidentError < 0.5f, $"{backend} {c.Name}: confident track max error {maxConfidentError} px");
        for (int i = 0; i < queries; i++)
        {
            // The first view keeps the queries.
            Assert.True((scene.Tracks[0].Positions.Span[i] - new System.Numerics.Vector2(track[2 * i], track[(2 * i) + 1])).Length() < 1e-3f);
        }

        Assert.True(maxVis < 0.05f, $"{backend} {c.Name}: visibility max abs {maxVis}");
        Assert.True(maxConf < 0.05f, $"{backend} {c.Name}: confidence max abs {maxConf}");
    }

    private sealed class SyncProgress(Action<double> report) : IProgress<double>
    {
        public void Report(double value) => report(value);
    }
}
