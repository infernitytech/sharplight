using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.ThreeD;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Hunyuan3D shape generation (<c>tencent/Hunyuan3D-2mini</c>, <c>-2</c>, <c>-2mv</c> and <c>-2.1</c>, the <c>hunyuan3d-dit-*</c> folders under
/// <c>~/models/3d</c>) against the authors' code: <c>tools/hunyuan3d-reference.py</c> writes the prepared image (multi-view: one per side), DINOv2 tokens,
/// noise, latents, a 65³ field and a mesh into the folder's <c>sharplight-reference/</c>. The GPU runs twice: with f16 matrix products disabled ("gpu f32", tight tolerances) and with the default kernels,
/// whose f16 rounding the sampler amplifies. Models without checkpoint or reference are skipped; the CPU runs for the mini model only
/// (<c>SHARPLIGHT_TEST_HUNYUAN3D_CPU=0</c> skips it, <c>=1</c> runs every model).
/// </summary>
public class Hunyuan3DTests
{
    private const string Mini = "Hunyuan3D-2mini/hunyuan3d-dit-v2-mini";

    private static readonly string Root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/3d");

    private static readonly string[] s_halfMatrices = [DeviceFeatures.MatrixF16, DeviceFeatures.MatrixF16Small];

    private static string? CpuSetting => Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_HUNYUAN3D_CPU");

    private static string ReferenceOf(string model) => Path.Combine(Root, model, "sharplight-reference");

    private static bool Available(string model)
        => File.Exists(Path.Combine(Root, model, "config.yaml")) && Directory.EnumerateFiles(Path.Combine(Root, model), "model*").Any()
            && File.Exists(Path.Combine(ReferenceOf(model), "reference.json"));

    private static IEnumerable<(string Name, DeviceSlot Slot, bool Exact)> Backends(string model)
    {
        if (Env.Vulkan() is { } gpu)
        {
            yield return ("gpu f32", gpu, true);
            yield return ("gpu", gpu, false);
        }

        if (CpuSetting == "1" || (model == Mini && CpuSetting != "0"))
        {
            yield return ("cpu", Env.Cpu(), true);
        }
    }

    private static void Log(string text) => TestContext.Current.SendDiagnosticMessage(text);

    [Theory]
    [InlineData(Mini)]
    [InlineData("Hunyuan3D-2mini/hunyuan3d-dit-v2-mini-turbo")]
    [InlineData("Hunyuan3D-2mini/hunyuan3d-dit-v2-mini-fast")]
    [InlineData("Hunyuan3D-2/hunyuan3d-dit-v2-0")]
    [InlineData("Hunyuan3D-2mv/hunyuan3d-dit-v2-mv")]
    [InlineData("Hunyuan3D-2.1/hunyuan3d-dit-v2-1")]
    public async Task MatchesTheAuthorsNetwork(string name)
    {
        if (!Available(name))
        {
            return;
        }

        string directory = ReferenceOf(name);
        var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "reference.json"))).RootElement;
        int steps = reference.GetProperty("steps").GetInt32();
        float guidance = reference.GetProperty("guidance").GetSingle();
        int resolution = reference.GetProperty("resolution").GetInt32();
        var views = Views(directory);
        var prepared = views.Count == 0 ? PngCodec.Read(Path.Combine(directory, "prepared.png")) : null;
        var context = Env.ReadFloats(Path.Combine(directory, "context.f32"));
        var noise = Env.ReadFloats(Path.Combine(directory, "noise.f32"));
        var trajectory = Env.ReadFloats(Path.Combine(directory, "trajectory.f32"));
        float[] sigmas = [.. reference.GetProperty("sigmas").EnumerateArray().Select(s => s.GetSingle())];
        var expectedLatents = Env.ReadFloats(Path.Combine(directory, "latents.f32"));
        var expectedField = Env.ReadFloats(Path.Combine(directory, "field64.f32"));
        var expectedMesh = MeshFiles.ReadPly(File.ReadAllBytes(Path.Combine(directory, "mesh.ply")));
        foreach (var (backend, slot, exact) in Backends(name))
        {
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions
            {
                ModelPath = Path.Combine(Root, name),
                Devices = [slot],
                DisabledFeatures = exact ? new HashSet<string>(s_halfMatrices, StringComparer.Ordinal) : [],
            }, TestContext.Current.CancellationToken);
            Assert.Equal("3d-generation", model.Description.Kind);
            using var generator = new TaskClientProvider([.. Env.TaskFactories()]).Create<IMeshGenerator>(model);
            var client = Assert.IsType<ShapeDiffusionMeshGeneratorClient>(generator);
            Assert.True(generator.Capabilities.SupportsDenoising);
            Assert.False(generator.Capabilities.SupportsColors);
            Assert.Equal(name.EndsWith("-turbo", StringComparison.Ordinal) ? 5 : 50, generator.Defaults.Steps);

            Assert.Equal(views.Count == 0 ? 1 : 4, generator.Capabilities.MaxImages);
            var (_, _, contextRms) = Env.Compare(prepared is null ? client.EncodeViews([.. views.Select(v => (v.Side, v.Prepared))]) : client.Encode(prepared), context);
            Log($"{name} {backend}: context rel rms {contextRms:g4}");
            Assert.True(contextRms < (exact ? 5e-4 : 5e-3), $"{backend}: context rel rms {contextRms}");

            // One network evaluation, before the steps and the guidance amplify differences.
            var expectedVelocity = Env.ReadFloats(Path.Combine(directory, "velocity.f32"));
            var velocity = client.Velocity(context, noise, 0f, reference.GetProperty("guidance_embed").GetBoolean() ? guidance : 1f, TestContext.Current.CancellationToken);
            var (_, _, velocityRms) = Env.Compare(velocity, expectedVelocity);
            Log($"{name} {backend}: velocity rel rms {velocityRms:g4}");
            Assert.True(velocityRms < (exact ? 1e-4 : 1e-3), $"{backend}: velocity rel rms {velocityRms}");

            // Every step from the reference's own latents: the sampler amplifies rounding by 10⁴ over ten guided steps (the authors' code too, see
            // perturbed_drift), so free-running latents only show agreement loosely.
            var stepInputs = new float[noise.Length];
            double worst = 0;
            for (int step = 0; step < steps; step++)
            {
                float delta = (step + 1 < steps ? sigmas[step + 1] : 1f) - sigmas[step];
                if (delta == 0f)
                {
                    continue;
                }

                Array.Copy(trajectory, step * noise.Length, stepInputs, 0, noise.Length);
                var guided = client.Velocity(context, stepInputs, sigmas[step], guidance, TestContext.Current.CancellationToken);
                double error = 0;
                double scale = 0;
                for (int i = 0; i < noise.Length; i++)
                {
                    double v = (trajectory[((step + 1) * noise.Length) + i] - trajectory[(step * noise.Length) + i]) / delta;
                    error += (guided[i] - v) * (guided[i] - v);
                    scale += v * v;
                }

                worst = Math.Max(worst, Math.Sqrt(error / scale));
            }

            Log($"{name} {backend}: worst guided step rel rms {worst:g4}");
            Assert.True(worst < (exact ? 1e-3 : 6e-2), $"{backend}: guided step rel rms {worst}");

            var stopwatch = System.Diagnostics.Stopwatch.StartNew();
            var latents = client.Denoise(context, noise, steps, guidance, cancellationToken: TestContext.Current.CancellationToken);
            var (_, _, latentRms) = Env.Compare(latents, expectedLatents);
            Log($"{name} {backend}: latents after {steps} steps rel rms {latentRms:g4} (reference under 1e-5 noise: {reference.GetProperty("perturbed_drift").GetDouble():g4}; "
                + $"{stopwatch.ElapsedMilliseconds} ms)");
            // Bounded by the authors' own drift where that is larger (2mv on three views drifts 0.17 under 1e-5 noise).
            double drift = reference.GetProperty("perturbed_drift").GetDouble();
            Assert.True(latentRms < (exact ? Math.Max(0.1, 2 * drift) : Math.Max(0.4, 3 * drift)), $"{backend}: latents rel rms {latentRms}");

            // The field on the reference's own latents, so the decoder is checked by itself.
            var field = client.Field(expectedLatents, 64, dense: true, cancellationToken: TestContext.Current.CancellationToken);
            var (fieldMax, _, fieldRms) = Env.Compare(field, expectedField);
            int disagree = 0;
            int inside = 0;
            for (int i = 0; i < field.Length; i++)
            {
                disagree += field[i] > 0 != expectedField[i] > 0 ? 1 : 0;
                inside += expectedField[i] > 0 ? 1 : 0;
            }

            Log($"{name} {backend}: field 65³ rel rms {fieldRms:g4}, max abs {fieldMax:g4}, {disagree} of {inside} inside points differ");
            Assert.True(fieldRms < (exact ? 1e-5 : 1e-3), $"{backend}: field rel rms {fieldRms}");
            Assert.True(disagree <= Math.Max(2, inside / 500), $"{backend}: {disagree} grid points on the other side of the surface");

            // The mesh of the reference's latents, coarse to fine, is the authors' dense one.
            float cell = 2.02f / resolution;
            var decoded = client.Extract(expectedLatents, resolution, dense: false, cancellationToken: TestContext.Current.CancellationToken);
            Log($"{name} {backend}: mesh of the reference's latents {decoded.VertexCount} / {decoded.TriangleCount} (reference {expectedMesh.VertexCount} / "
                + $"{expectedMesh.TriangleCount}), chamfer {MeshMetrics.Chamfer(decoded, expectedMesh):g4}");
            Assert.InRange((double)decoded.VertexCount / expectedMesh.VertexCount, 0.995, 1.005);
            Assert.True(MeshMetrics.Chamfer(decoded, expectedMesh) < 0.01 * cell);

            // End to end from the same noise, and dense as a check of the refinement.
            stopwatch.Restart();
            var mesh = client.Extract(latents, resolution, dense: false, cancellationToken: TestContext.Current.CancellationToken);
            long refined = stopwatch.ElapsedMilliseconds;
            double chamfer = MeshMetrics.Chamfer(mesh, expectedMesh);
            double volume = MeshMetrics.SignedVolume(mesh);
            double expectedVolume = MeshMetrics.SignedVolume(expectedMesh);
            Log($"{name} {backend}: mesh {mesh.VertexCount} / {mesh.TriangleCount} (reference {expectedMesh.VertexCount} / {expectedMesh.TriangleCount}), "
                + $"chamfer {chamfer:g4}, volume {volume:g4} (reference {expectedVolume:g4}), {refined} ms");
            double spread = exact ? 0.02 : 0.1;
            Assert.InRange((double)mesh.VertexCount / expectedMesh.VertexCount, 1 - spread, 1 + spread);
            Assert.True(chamfer < (exact ? 0.2 : 0.5) * cell, $"{backend}: chamfer distance {chamfer}");
            Assert.InRange(volume / expectedVolume, 1 - spread, 1 + spread);
            if (backend == "gpu")
            {
                stopwatch.Restart();
                var dense = client.Extract(latents, resolution, dense: true, cancellationToken: TestContext.Current.CancellationToken);
                Log($"{name} {backend}: dense grid {dense.VertexCount} / {dense.TriangleCount}, {stopwatch.ElapsedMilliseconds} ms");
                Assert.InRange((double)mesh.VertexCount / dense.VertexCount, 0.999, 1.001);
                Assert.True(MeshMetrics.Chamfer(mesh, dense) < 1e-4);
                if (views.Count > 0)
                {
                    await GeneratesFromViews(generator, directory, views);
                }
            }
        }
    }

    // The views of a multi-view reference (prepared-<side>.png), in side order; none for a single-image one.
    private static List<(ObjectSide Side, string Tag, RgbImage Prepared)> Views(string directory)
        => [.. Enum.GetValues<ObjectSide>().Select(side => (side, Tag: side.ToString().ToLowerInvariant()))
            .Where(v => File.Exists(Path.Combine(directory, $"prepared-{v.Tag}.png")))
            .Select(v => (v.side, v.Tag, PngCodec.Read(Path.Combine(directory, $"prepared-{v.Tag}.png"))))];

    // A multi-view request end to end: the RGBA views in another order with their sides and cut-outs give the object of the views in side order.
    private static async Task GeneratesFromViews(IMeshGenerator generator, string directory, List<(ObjectSide Side, string Tag, RgbImage Prepared)> views)
    {
        var token = TestContext.Current.CancellationToken;
        var sided = SidedViews(directory, views);
        var options = new MeshGenerationOptions { Resolution = 64, Diffusion = new MeshDiffusionOptions { Steps = 8, Seed = 7 } };
        var request = new MeshGenerationRequest { Views = sided };
        var mesh = (await generator.GenerateAsync(request, options, null, token)).Mesh;
        var reversed = new MeshGenerationRequest { Views = [.. Enumerable.Reverse(sided)] };
        var same = (await generator.GenerateAsync(reversed, options, null, token)).Mesh;
        Log($"views end to end: {mesh.VertexCount} / {mesh.TriangleCount}, reversed request chamfer {MeshMetrics.Chamfer(mesh, same):g4}");
        Assert.True(mesh.VertexCount > 500);
        Assert.True(MeshMetrics.Chamfer(mesh, same) < 1e-3, "the order of the views in the request changed the object");
        var front = (await generator.GenerateAsync(new MeshGenerationRequest { Views = [sided[0] with { Side = null }] }, options, null, token)).Mesh;
        Assert.True(front.VertexCount > 500);
        await Assert.ThrowsAsync<ArgumentException>(() => generator.GenerateAsync(request with { Views = [.. sided.Select(v => v with { Side = ObjectSide.Front })] }, options, null, token));
        await Assert.ThrowsAsync<ArgumentException>(() => generator.GenerateAsync(request with { Views = [.. sided, .. sided] }, options, null, token));
    }

    // The RGBA views of the reference folder with their sides and cut-outs.
    private static MeshGenerationView[] SidedViews(string directory, List<(ObjectSide Side, string Tag, RgbImage Prepared)> views)
        => [.. views.Select(v =>
        {
            var image = PngCodec.Decode(File.ReadAllBytes(Path.Combine(directory, $"image-{v.Tag}.png")), out var alpha);
            return new MeshGenerationView(image, alpha, v.Side);
        })];

    /// <summary>The authors' <c>ImageProcessorV2</c> on the RGBA input: OpenCV's area and cubic resizes are reproduced to a level.</summary>
    [Fact]
    public void PreparesTheImageLikeTheAuthors()
    {
        if (!Available(Mini))
        {
            return;
        }

        string directory = ReferenceOf(Mini);
        var image = PngCodec.Decode(File.ReadAllBytes(Path.Combine(directory, "image.png")), out var alpha);
        Assert.NotNull(alpha);
        Compare(ShapeImagePreparation.Frame(image, alpha, 0.85f), PngCodec.Read(Path.Combine(directory, "framed.png")), 2, "framed");
        Compare(ShapeImagePreparation.Prepare(image, alpha, true, 0.85f, 512), PngCodec.Read(Path.Combine(directory, "prepared.png")), 4, "prepared");
    }

    private static void Compare(RgbImage actual, RgbImage expected, int tolerance, string what)
    {
        Assert.Equal((expected.Width, expected.Height), (actual.Width, actual.Height));
        int max = 0;
        int off = 0;
        for (int i = 0; i < actual.Rgb.Length; i++)
        {
            int d = Math.Abs(actual.Rgb.Span[i] - expected.Rgb.Span[i]);
            max = Math.Max(max, d);
            off += d > 0 ? 1 : 0;
        }

        Log($"Hunyuan3D {what}: {off} of {actual.Rgb.Length} bytes differ, max {max}");
        Assert.True(max <= tolerance, $"{what}: max {max}");
        Assert.True(off <= actual.Rgb.Length / 50, $"{what}: {off} bytes differ");
    }

    [Fact]
    public async Task Package_RoundTrips_AndGenerates()
    {
        if (!Available(Mini))
        {
            return;
        }

        string directory = ReferenceOf(Mini);
        var image = PngCodec.Decode(File.ReadAllBytes(Path.Combine(directory, "image.png")), out var alpha);
        string temp = Path.Combine(Path.GetTempPath(), "sl-hunyuan3d-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);
        try
        {
            string package = Path.Combine(temp, "hunyuan3d.slm");
            TestHost.Packages.Convert(Path.Combine(Root, Mini), package, cancellationToken: TestContext.Current.CancellationToken);
            var slot = Env.Vulkan() ?? Env.Cpu();
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = package, Devices = [slot] }, TestContext.Current.CancellationToken);
            using var generator = new TaskClientProvider([.. Env.TaskFactories()]).Create<IMeshGenerator>(model);
            var request = MeshGenerationRequest.FromImage(image, alpha);
            var options = new MeshGenerationOptions { Resolution = 64, Diffusion = new MeshDiffusionOptions { Steps = 8, Seed = 7 } };
            var reports = new List<double>();
            var token = TestContext.Current.CancellationToken;
            var first = (await generator.GenerateAsync(request, options, new ListProgress(reports), token)).Mesh;
            Assert.True(first.VertexCount > 500);
            Assert.True(first.Colors.IsEmpty);
            Assert.Equal(1.0, reports[^1]);
            Assert.Equal(reports.Order(), reports);
            var again = (await generator.GenerateAsync(request, options, null, token)).Mesh;
            Assert.True(MeshMetrics.Chamfer(first, again) < 1e-3, "the same seed gives another object");
            var other = (await generator.GenerateAsync(request, options with { Diffusion = new MeshDiffusionOptions { Steps = 8, Seed = 8 } }, null, token)).Mesh;
            Assert.NotEqual(first.VertexCount, other.VertexCount);
            if (Env.Vulkan() is not null)
            {
                var stopwatch = System.Diagnostics.Stopwatch.StartNew();
                var full = (await generator.GenerateAsync(request, new MeshGenerationOptions { Diffusion = new MeshDiffusionOptions { Seed = 7 } }, null, token)).Mesh;
                Log($"Hunyuan3D default settings (50 steps, 256 cells): {full.VertexCount} / {full.TriangleCount} in {stopwatch.ElapsedMilliseconds} ms");
                Assert.True(MeshMetrics.SignedVolume(full) > 0, "the triangles face inward");
            }

            await Assert.ThrowsAsync<ArgumentException>(() => generator.GenerateAsync(new MeshGenerationRequest { Prompt = "a chair" }, null, null, token));
            await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => generator.GenerateAsync(request, options with { Diffusion = new MeshDiffusionOptions { Steps = 0, Seed = 7 } }, null, token));
        }
        finally
        {
            Directory.Delete(temp, true);
        }
    }

    /// <summary>A 2mv package keeps the multi-view encoder and rebuilds the denoiser for the request's view count, as the folder does.</summary>
    [Fact]
    public async Task MultiViewPackage_RebuildsTheDenoiserPerViewCount()
    {
        const string Name = "Hunyuan3D-2mv/hunyuan3d-dit-v2-mv";
        if (!Available(Name))
        {
            return;
        }

        string directory = ReferenceOf(Name);
        var views = Views(directory);
        var request = new MeshGenerationRequest { Views = SidedViews(directory, views) };
        var options = new MeshGenerationOptions { Resolution = 48, Diffusion = new MeshDiffusionOptions { Steps = 4, Seed = 3 } };
        var token = TestContext.Current.CancellationToken;
        var slot = Env.Vulkan() ?? Env.Cpu();
        string temp = Path.Combine(Path.GetTempPath(), "sl-hunyuan3d-mv-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);
        try
        {
            string package = Path.Combine(temp, "hunyuan3d-mv.slm");
            TestHost.Packages.Convert(Path.Combine(Root, Name), package, cancellationToken: TestContext.Current.CancellationToken);
            Mesh3D expected;
            using (var folder = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = Path.Combine(Root, Name), Devices = [slot] }, TestContext.Current.CancellationToken))
            using (var generator = new TaskClientProvider([.. Env.TaskFactories()]).Create<IMeshGenerator>(folder))
            {
                expected = (await generator.GenerateAsync(request, options, null, token)).Mesh;
            }

            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = package, Devices = [slot] }, TestContext.Current.CancellationToken);
            using var packaged = new TaskClientProvider([.. Env.TaskFactories()]).Create<IMeshGenerator>(model);
            Assert.Equal(4, packaged.Capabilities.MaxImages);
            var mesh = (await packaged.GenerateAsync(request, options, null, token)).Mesh;
            Log($"2mv package: {mesh.VertexCount} vertices (folder {expected.VertexCount}), chamfer {MeshMetrics.Chamfer(mesh, expected):g4}");
            Assert.True(mesh.VertexCount > 100);
            Assert.True(MeshMetrics.Chamfer(mesh, expected) < 1e-3);
        }
        finally
        {
            Directory.Delete(temp, true);
        }
    }

    private sealed class ListProgress(List<double> reports) : IProgress<double>
    {
        public void Report(double value) => reports.Add(value);
    }
}
