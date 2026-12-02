using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.ThreeD;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Hunyuan3D shape generation (<c>tencent/Hunyuan3D-2mini</c> and <c>-2</c>, the <c>hunyuan3d-dit-*</c> folders under <c>~/models/3d</c>) against the authors'
/// code: <c>tools/hunyuan3d-reference.py</c> writes the prepared image, DINOv2 tokens, noise, latents, a 65³ field and a mesh into the folder's
/// <c>sharplight-reference/</c>. The GPU runs twice: with f16 matrix products disabled ("gpu f32", tight tolerances) and with the default kernels,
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
    public void MatchesTheAuthorsNetwork(string name)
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
        var prepared = PngCodec.Read(Path.Combine(directory, "prepared.png"));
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
            });
            Assert.Equal("3d-generation", model.Description.Kind);
            using var generator = new TaskClientProvider([.. Env.TaskFactories()]).Create<IMeshGenerator>(model);
            var client = Assert.IsType<ShapeDiffusionMeshGeneratorClient>(generator);
            Assert.True(generator.Capabilities.Denoises);
            Assert.False(generator.Capabilities.HasColors);
            Assert.Equal(name.EndsWith("-turbo", StringComparison.Ordinal) ? 5 : 50, generator.Capabilities.DefaultSteps);

            var (_, _, contextRms) = Env.Compare(client.Encode(prepared), context);
            Log($"{name} {backend}: context rel rms {contextRms:g4}");
            Assert.True(contextRms < (exact ? 5e-4 : 5e-3), $"{backend}: context rel rms {contextRms}");

            // One network evaluation, before the steps and the guidance amplify differences.
            var expectedVelocity = Env.ReadFloats(Path.Combine(directory, "velocity.f32"));
            var velocity = client.Velocity(context, noise, 0f, reference.GetProperty("guidance_embed").GetBoolean() ? guidance : 1f);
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
                var guided = client.Velocity(context, stepInputs, sigmas[step], guidance);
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
            var latents = client.Denoise(context, noise, steps, guidance);
            var (_, _, latentRms) = Env.Compare(latents, expectedLatents);
            Log($"{name} {backend}: latents after {steps} steps rel rms {latentRms:g4} (reference under 1e-5 noise: {reference.GetProperty("perturbed_drift").GetDouble():g4}; "
                + $"{stopwatch.ElapsedMilliseconds} ms)");
            Assert.True(latentRms < (exact ? 0.1 : 0.4), $"{backend}: latents rel rms {latentRms}");

            // The field on the reference's own latents, so the decoder is checked by itself.
            var field = client.Field(expectedLatents, 64, dense: true);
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
            var decoded = client.Extract(expectedLatents, resolution, dense: false);
            Log($"{name} {backend}: mesh of the reference's latents {decoded.VertexCount} / {decoded.TriangleCount} (reference {expectedMesh.VertexCount} / "
                + $"{expectedMesh.TriangleCount}), chamfer {MeshMetrics.Chamfer(decoded, expectedMesh):g4}");
            Assert.InRange((double)decoded.VertexCount / expectedMesh.VertexCount, 0.995, 1.005);
            Assert.True(MeshMetrics.Chamfer(decoded, expectedMesh) < 0.01 * cell);

            // End to end from the same noise, and dense as a check of the refinement.
            stopwatch.Restart();
            var mesh = client.Extract(latents, resolution, dense: false);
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
                var dense = client.Extract(latents, resolution, dense: true);
                Log($"{name} {backend}: dense grid {dense.VertexCount} / {dense.TriangleCount}, {stopwatch.ElapsedMilliseconds} ms");
                Assert.InRange((double)mesh.VertexCount / dense.VertexCount, 0.999, 1.001);
                Assert.True(MeshMetrics.Chamfer(mesh, dense) < 1e-4);
            }
        }
    }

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

    private static void Compare(ImageInput actual, ImageInput expected, int tolerance, string what)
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
            TestHost.Converter.Convert(Path.Combine(Root, Mini), package);
            var slot = Env.Vulkan() ?? Env.Cpu();
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = package, Devices = [slot] });
            using var generator = new TaskClientProvider([.. Env.TaskFactories()]).Create<IMeshGenerator>(model);
            var request = new MeshGenerationRequest { Image = image, ForegroundAlpha = alpha };
            var options = new MeshGenerationOptions { Resolution = 64, Steps = 8, Seed = 7 };
            var reports = new List<double>();
            var token = TestContext.Current.CancellationToken;
            var first = await generator.GenerateAsync(request, options, new ListProgress(reports), token);
            Assert.True(first.VertexCount > 500);
            Assert.True(first.Colors.IsEmpty);
            Assert.Equal(1.0, reports[^1]);
            Assert.Equal(reports.Order(), reports);
            var again = await generator.GenerateAsync(request, options, null, token);
            Assert.True(MeshMetrics.Chamfer(first, again) < 1e-3, "the same seed gives another object");
            var other = await generator.GenerateAsync(request, options with { Seed = 8 }, null, token);
            Assert.NotEqual(first.VertexCount, other.VertexCount);
            if (Env.Vulkan() is not null)
            {
                var stopwatch = System.Diagnostics.Stopwatch.StartNew();
                var full = await generator.GenerateAsync(request, new MeshGenerationOptions { Seed = 7 }, null, token);
                Log($"Hunyuan3D default settings (50 steps, 256 cells): {full.VertexCount} / {full.TriangleCount} in {stopwatch.ElapsedMilliseconds} ms");
                Assert.True(MeshMetrics.SignedVolume(full) > 0, "the triangles face inward");
            }

            await Assert.ThrowsAsync<ArgumentException>(() => generator.GenerateAsync(new MeshGenerationRequest { Prompt = "a chair" }, null, null, token));
            await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => generator.GenerateAsync(request, options with { Steps = 0 }, null, token));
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
