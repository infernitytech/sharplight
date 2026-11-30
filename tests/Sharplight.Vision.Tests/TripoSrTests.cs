using System.Numerics;
using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.ThreeD;

namespace Sharplight.Vision.Tests;

/// <summary>
/// TripoSR (<c>stabilityai/TripoSR</c> in <c>~/models/3d/TripoSR</c>) against the authors' code: <c>tools/triposr-reference.py</c> writes the prepared
/// image, the triplanes, a 64³ density grid and a 256³ reference mesh into <c>sharplight-reference/</c>. Skipped without the checkpoint or the reference.
/// </summary>
public class TripoSrTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string ModelDir = Path.Combine(Home, "models/3d/TripoSR");
    private static readonly string ReferenceDir = Path.Combine(ModelDir, "sharplight-reference");

    private static bool Available => File.Exists(Path.Combine(ModelDir, "model.ckpt")) && File.Exists(Path.Combine(ReferenceDir, "reference.json"));

    private static IEnumerable<(string Name, DeviceSlot Slot)> Backends()
    {
        if (Env.Vulkan() is { } gpu)
        {
            yield return ("gpu", gpu);
        }

        if (Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_TRIPOSR_CPU") != "0")
        {
            yield return ("cpu", Env.Cpu());
        }
    }

    [Fact]
    public async Task MatchesTheAuthorsNetwork()
    {
        if (!Available)
        {
            return;
        }

        var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(ReferenceDir, "reference.json"))).RootElement;
        var prepared = PngCodec.Read(Path.Combine(ReferenceDir, "prepared.png"));
        var expectedPlanes = Env.ReadFloats(Path.Combine(ReferenceDir, "scene_codes.f32"));
        var expectedDensity = Env.ReadFloats(Path.Combine(ReferenceDir, "density64.f32"));
        var referenceMesh = MeshFiles.ReadPly(File.ReadAllBytes(Path.Combine(ReferenceDir, "mesh.ply")));
        float threshold = reference.GetProperty("threshold").GetSingle();
        foreach (var (backend, slot) in Backends())
        {
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = ModelDir, Devices = [slot] });
            Assert.Equal("3d-generation", model.Description.Kind);
            using var generator = new TaskClientProvider([.. Env.TaskFactories()]).Create<IMeshGenerator>(model);
            Assert.True(generator.Capabilities.AcceptsImage);
            Assert.False(generator.Capabilities.AcceptsPrompt);
            var client = Assert.IsType<TriplaneMeshGeneratorClient>(generator);

            var planes = client.Triplanes(prepared);
            var (maxAbs, maxRel, rms) = Env.Compare(planes, expectedPlanes);
            TestContext.Current.SendDiagnosticMessage($"TripoSR {backend} triplanes: max abs {maxAbs:g4}, max rel {maxRel:g4}, rel rms {rms:g4}");
            Assert.True(rms < 2e-3, $"{backend}: triplanes rel rms {rms}");

            // The density grid on the reference's own triplanes, so the decoder is checked by itself.
            var density = client.DensityGrid(expectedPlanes, 64);
            int agree = 0;
            int inside = 0;
            double logError = 0;
            for (int i = 0; i < density.Length; i++)
            {
                bool a = density[i] > threshold;
                bool b = expectedDensity[i] > threshold;
                agree += a == b ? 1 : 0;
                inside += b ? 1 : 0;
                logError = Math.Max(logError, Math.Abs(Math.Log(Math.Max(density[i], 1e-30)) - Math.Log(Math.Max(expectedDensity[i], 1e-30))));
            }

            TestContext.Current.SendDiagnosticMessage($"TripoSR {backend} density 64³: {density.Length - agree} of {inside} inside cells differ, max |Δ log density| {logError:g4}");
            Assert.Equal(reference.GetProperty("density64_inside").GetInt32(), inside);
            Assert.True(density.Length - agree <= Math.Max(2, inside / 500), $"{backend}: {density.Length - agree} grid points on the other side of the surface");
            Assert.True(logError < 0.02, $"{backend}: max log density error {logError}");

            // End to end at TripoSR's default resolution, compared with the reference mesh (turned like the engine's output).
            var progress = new Progress<double>(_ => { });
            await generator.GenerateAsync(new MeshGenerationRequest { Image = prepared }, new MeshGenerationOptions { RemoveBackground = false }, null,
                TestContext.Current.CancellationToken);   // warm-up: compiles the density and point graphs
            var stopwatch = System.Diagnostics.Stopwatch.StartNew();
            var mesh = await generator.GenerateAsync(new MeshGenerationRequest { Image = prepared }, new MeshGenerationOptions { RemoveBackground = false }, progress,
                TestContext.Current.CancellationToken);
            TestContext.Current.SendDiagnosticMessage($"TripoSR {backend}: image to 256³ mesh in {stopwatch.ElapsedMilliseconds} ms");
            var expected = Turn(referenceMesh);
            double vertexRatio = (double)mesh.VertexCount / expected.VertexCount;
            double chamfer = Chamfer(mesh, expected);
            var meanColor = MeanColor(mesh);
            var expectedColor = MeanColor(expected);
            TestContext.Current.SendDiagnosticMessage(
                $"TripoSR {backend} mesh: {mesh.VertexCount} vertices / {mesh.TriangleCount} triangles (reference {expected.VertexCount} / {expected.TriangleCount}), " +
                $"chamfer {chamfer:g4}, mean colour {meanColor} vs {expectedColor}");
            Assert.InRange(vertexRatio, 0.98, 1.02);
            Assert.True(chamfer < 2e-3, $"{backend}: chamfer distance {chamfer}");
            Assert.True(Vector3.Distance(meanColor, expectedColor) < 2f, $"{backend}: mean colour {meanColor} vs {expectedColor}");
            Assert.False(mesh.Normals.IsEmpty);
            double volume = SignedVolume(mesh);
            TestContext.Current.SendDiagnosticMessage($"TripoSR {backend}: volume {volume:g4} (reference {SignedVolume(expected):g4})");
            Assert.True(volume > 0, $"{backend}: the triangles face inward (volume {volume})");
        }
    }

    [Fact]
    public async Task Package_RoundTrips_AndOtherResolutionsRebuildTheDensityGraph()
    {
        if (!Available)
        {
            return;
        }

        var prepared = PngCodec.Read(Path.Combine(ReferenceDir, "prepared.png"));
        var expectedPlanes = Env.ReadFloats(Path.Combine(ReferenceDir, "scene_codes.f32"));
        string dir = Path.Combine(Path.GetTempPath(), "sl-triposr-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string package = Path.Combine(dir, "triposr.slm");
            TestHost.Converter.Convert(ModelDir, package);
            var slot = Env.Vulkan() ?? Env.Cpu();
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = package, Devices = [slot] });
            Assert.Equal("3d-generation", model.Description.Kind);
            using var generator = new TaskClientProvider([.. Env.TaskFactories()]).Create<IMeshGenerator>(model);
            var client = Assert.IsType<TriplaneMeshGeneratorClient>(generator);
            var (_, _, rms) = Env.Compare(client.Triplanes(prepared), expectedPlanes);
            Assert.True(rms < 2e-3, $"package: triplanes rel rms {rms}");
            var coarse = await generator.GenerateAsync(new MeshGenerationRequest { Image = prepared }, new MeshGenerationOptions { Resolution = 96, RemoveBackground = false },
                null, TestContext.Current.CancellationToken);
            var fine = await generator.GenerateAsync(new MeshGenerationRequest { Image = prepared }, new MeshGenerationOptions { Resolution = 160, RemoveBackground = false },
                null, TestContext.Current.CancellationToken);
            Assert.True(coarse.VertexCount > 1000);
            Assert.True(fine.VertexCount > 2 * coarse.VertexCount);
            Assert.True(Chamfer(coarse, fine) < 0.01, "the resolutions disagree on the surface");
            // A background removed from the prepared image's flat gray keeps the object.
            var removed = await generator.GenerateAsync(new MeshGenerationRequest { Image = prepared }, new MeshGenerationOptions { Resolution = 96 },
                null, TestContext.Current.CancellationToken);
            Assert.True(removed.VertexCount > 1000);
            await Assert.ThrowsAsync<ArgumentException>(() => generator.GenerateAsync(new MeshGenerationRequest { Prompt = "a chair" }, null, null,
                TestContext.Current.CancellationToken));
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    /// <summary>
    /// A photo with a textured background (TripoSR's <c>examples/captured.jpeg</c> at 768×1024 as <c>sharplight-photo/photo.png</c>), matted by BiRefNet
    /// (<c>~/models/vision/BiRefNet</c>, or the folder named by <c>SHARPLIGHT_TRIPOSR_MATTING</c>) through <see cref="ISemanticSegmenter"/> and rounded to
    /// bytes as Studio's 3D page does, then generated with <see cref="MeshGenerationRequest.ForegroundAlpha"/>. The reference is TripoSR's run.py path
    /// fed the same cut-out: with <c>SHARPLIGHT_TRIPOSR_WRITE_CUTOUT=1</c> this test writes <c>matte.u8</c> and the RGBA <c>cutout.png</c> next to the
    /// photo, then <c>tools/triposr-reference.py SRC MODEL_DIR sharplight-photo/cutout.png sharplight-photo</c> writes the reference beside them.
    /// Skipped without the checkpoint, the matting model, the photo or its reference.
    /// </summary>
    [Fact]
    public async Task PhotoMattedByBiRefNet_MatchesRunPyOnTheSameCutOut()
    {
        string photoDir = Path.Combine(ModelDir, "sharplight-photo");
        string mattingDir = Path.Combine(Home, "models/vision", Environment.GetEnvironmentVariable("SHARPLIGHT_TRIPOSR_MATTING") ?? "BiRefNet");
        string photoPath = Path.Combine(photoDir, "photo.png");
        string mattePath = Path.Combine(photoDir, "matte.u8");
        if (!File.Exists(Path.Combine(ModelDir, "model.ckpt")) || !File.Exists(photoPath) || !File.Exists(Path.Combine(mattingDir, "model.safetensors")))
        {
            return;
        }

        var photo = PngCodec.Read(photoPath);
        var alpha = await Matte(mattingDir, photo);
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_TRIPOSR_WRITE_CUTOUT") == "1")
        {
            File.WriteAllBytes(mattePath, alpha);
            File.WriteAllBytes(Path.Combine(photoDir, "cutout.png"), PngCodec.EncodeRgba(photo, alpha));
            TestContext.Current.SendDiagnosticMessage($"wrote {mattePath} and cutout.png; now run tools/triposr-reference.py on the cut-out");
        }

        if (!File.Exists(mattePath) || !File.Exists(Path.Combine(photoDir, "reference.json")))
        {
            return;
        }

        // The matte of this run against the one the reference was made from (BiRefNet's own GPU / CPU differences stay within a few levels).
        var cutoutAlpha = File.ReadAllBytes(mattePath);
        Assert.Equal(cutoutAlpha.Length, alpha.Length);
        int matteOff = 0;
        int matteMax = 0;
        int foreground = 0;
        for (int i = 0; i < alpha.Length; i++)
        {
            int d = Math.Abs(alpha[i] - cutoutAlpha[i]);
            matteOff += d > 0 ? 1 : 0;
            matteMax = Math.Max(matteMax, d);
            foreground += cutoutAlpha[i] >= 128 ? 1 : 0;
        }

        TestContext.Current.SendDiagnosticMessage(
            $"TripoSR photo: matte {foreground} of {alpha.Length} pixels foreground; this run differs from the cut-out's in {matteOff} pixels, max {matteMax} levels");
        Assert.True(matteMax <= 3, $"the matte differs from the cut-out's by up to {matteMax} levels");
        Assert.InRange(foreground, alpha.Length / 20, alpha.Length / 2);

        // run.py's preparation of the same RGBA cut-out: identical bytes.
        var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(photoDir, "reference.json"))).RootElement;
        var expectedPrepared = PngCodec.Read(Path.Combine(photoDir, "prepared.png"));
        var prepared = TriplaneImagePreparation.Prepare(photo, cutoutAlpha, true, 0.85f);
        Assert.Equal((expectedPrepared.Width, expectedPrepared.Height), (prepared.Width, prepared.Height));
        Assert.True(expectedPrepared.Rgb.AsSpan().SequenceEqual(prepared.Rgb), "the prepared image differs from run.py's");

        var expectedPlanes = Env.ReadFloats(Path.Combine(photoDir, "scene_codes.f32"));
        var expected = Turn(MeshFiles.ReadPly(File.ReadAllBytes(Path.Combine(photoDir, "mesh.ply"))));
        Assert.Equal(reference.GetProperty("vertices").GetInt32(), expected.VertexCount);
        foreach (var (backend, slot) in Backends())
        {
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = ModelDir, Devices = [slot] });
            using var generator = new TaskClientProvider([.. Env.TaskFactories()]).Create<IMeshGenerator>(model);
            var client = Assert.IsType<TriplaneMeshGeneratorClient>(generator);
            var (_, _, rms) = Env.Compare(client.Triplanes(prepared), expectedPlanes);
            TestContext.Current.SendDiagnosticMessage($"TripoSR photo {backend}: triplanes rel rms {rms:g4}");
            Assert.True(rms < 2e-3, $"{backend}: triplanes rel rms {rms}");

            // End to end from the photo and this run's matte, as Studio chains them.
            var mesh = await generator.GenerateAsync(new MeshGenerationRequest { Image = photo, ForegroundAlpha = alpha }, null, null,
                TestContext.Current.CancellationToken);
            double vertexRatio = (double)mesh.VertexCount / expected.VertexCount;
            double chamfer = Chamfer(mesh, expected);
            var meanColor = MeanColor(mesh);
            var expectedColor = MeanColor(expected);
            TestContext.Current.SendDiagnosticMessage(
                $"TripoSR photo {backend} mesh: {mesh.VertexCount} vertices / {mesh.TriangleCount} triangles (reference {expected.VertexCount} / {expected.TriangleCount}), " +
                $"chamfer {chamfer:g4}, mean colour {meanColor} vs {expectedColor}");
            Assert.InRange(vertexRatio, 0.98, 1.02);
            Assert.True(chamfer < 2e-3, $"{backend}: chamfer distance {chamfer}");
            Assert.True(Vector3.Distance(meanColor, expectedColor) < 2f, $"{backend}: mean colour {meanColor} vs {expectedColor}");
            Assert.True(SignedVolume(mesh) > 0, $"{backend}: the triangles face inward");
        }
    }

    // The matte as Studio's 3D page takes it (ThreeDPageViewModel.RemoveBackgroundAsync): SemanticSegmentation.Alpha rounded to bytes.
    private static async Task<byte[]> Matte(string mattingDir, ImageInput photo)
    {
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = mattingDir, Devices = [Env.Vulkan() ?? Env.Cpu()] });
        using var segmenter = new TaskClientProvider([.. Env.TaskFactories()]).Create<ISemanticSegmenter>(model);
        var result = await segmenter.SegmentAsync(photo, cancellationToken: TestContext.Current.CancellationToken);
        Assert.False(result.Alpha.IsEmpty, "the matting model gave no alpha matte");
        Assert.Equal((photo.Width, photo.Height), (result.Width, result.Height));
        ReadOnlySpan<float> matte = result.Alpha.Span;
        var alpha = new byte[matte.Length];
        for (int i = 0; i < alpha.Length; i++)
        {
            alpha[i] = (byte)Math.Clamp((matte[i] * 255f) + 0.5f, 0, 255);
        }

        return alpha;
    }

    // The engine's output orientation: (x, y, z) → (−y, z, −x).
    private static Mesh3D Turn(Mesh3D mesh)
    {
        var p = new float[mesh.Positions.Length];
        ReadOnlySpan<float> q = mesh.Positions.Span;
        for (int v = 0; v < mesh.VertexCount; v++)
        {
            p[3 * v] = -q[(3 * v) + 1];
            p[(3 * v) + 1] = q[(3 * v) + 2];
            p[(3 * v) + 2] = -q[3 * v];
        }

        return new Mesh3D(p, mesh.Indices, mesh.Colors);
    }

    private static Vector3 MeanColor(Mesh3D mesh)
    {
        var sum = Vector3.Zero;
        ReadOnlySpan<byte> colors = mesh.Colors.Span;
        for (int v = 0; v < mesh.VertexCount; v++)
        {
            sum += new Vector3(colors[3 * v], colors[(3 * v) + 1], colors[(3 * v) + 2]);
        }

        return sum / mesh.VertexCount;
    }

    // The enclosed volume by the divergence theorem: positive when the triangles wind counter-clockwise seen from outside.
    private static double SignedVolume(Mesh3D mesh)
    {
        double volume = 0;
        ReadOnlySpan<int> indices = mesh.Indices.Span;
        for (int t = 0; t < indices.Length; t += 3)
        {
            var a = mesh.Position(indices[t]);
            volume += Vector3.Dot(a, Vector3.Cross(mesh.Position(indices[t + 1]), mesh.Position(indices[t + 2]))) / 6.0;
        }

        return volume;
    }

    // Symmetric mean nearest-vertex distance, with a hash grid.
    private static double Chamfer(Mesh3D a, Mesh3D b) => (OneWay(a, b) + OneWay(b, a)) / 2;

    private static double OneWay(Mesh3D from, Mesh3D to)
    {
        const float Cell = 0.02f;
        var buckets = new Dictionary<(int, int, int), List<Vector3>>();
        (int, int, int) Key(Vector3 p) => ((int)MathF.Floor(p.X / Cell), (int)MathF.Floor(p.Y / Cell), (int)MathF.Floor(p.Z / Cell));
        for (int v = 0; v < to.VertexCount; v++)
        {
            var p = to.Position(v);
            var key = Key(p);
            if (!buckets.TryGetValue(key, out var list))
            {
                buckets[key] = list = [];
            }

            list.Add(p);
        }

        double sum = 0;
        for (int v = 0; v < from.VertexCount; v++)
        {
            var p = from.Position(v);
            var (x, y, z) = Key(p);
            float best = Cell * 2;
            for (int dx = -1; dx <= 1; dx++)
            {
                for (int dy = -1; dy <= 1; dy++)
                {
                    for (int dz = -1; dz <= 1; dz++)
                    {
                        if (buckets.TryGetValue((x + dx, y + dy, z + dz), out var list))
                        {
                            foreach (var q in list)
                            {
                                best = MathF.Min(best, Vector3.Distance(p, q));
                            }
                        }
                    }
                }
            }

            sum += best;
        }

        return sum / from.VertexCount;
    }
}
