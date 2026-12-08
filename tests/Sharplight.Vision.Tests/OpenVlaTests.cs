using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Imaging;
using Sharplight.Robotics;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// OpenVLA (#29) against the checkpoint's own remote code (<c>tools/vla-reference/reference_openvla.py</c>: PrismaticProcessor, the fused
/// DINOv2 + SigLIP backbone and projector, <c>predict_action</c> with greedy decoding). The references sit in <c>sharplight-reference/</c> of
/// each model folder: <c>&lt;name&gt;.json</c> (prompt ids, action tokens, actions) and <c>&lt;name&gt;.f32</c> (the projector's rows for the image
/// <c>scene.png</c>). The tiny random checkpoint (<c>tools/vla-reference/mk_tiny_openvla.py</c>, artifact <c>models/tiny-openvla-issue-29.tar.gz</c>,
/// extract into <c>~/models/vla</c>) runs on the CPU (float32 reference); <c>openvla/openvla-7b</c> on the GPU (bfloat16 CUDA reference).
/// Skipped without the checkpoints or their references.
/// </summary>
public class OpenVlaTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string TinyDir = Path.Combine(Home, "models/vla/tiny-openvla");
    private static readonly string RealDir = Path.Combine(Home, "models/vla/openvla-7b");
    private static readonly string TinyV01Dir = Path.Combine(Home, "models/vla/tiny-openvla-v01");
    private static readonly string V01Dir = Path.Combine(Home, "models/vla/openvla-v01-7b");

    private static string ReferenceDir(string model) => Path.Combine(model, "sharplight-reference");

    private static bool Available(string model, string reference)
        => Sharplight.Tests.ModelFiles.IsHfCheckpoint(model) && File.Exists(Path.Combine(ReferenceDir(model), reference + ".json"));

    private static RgbImage Scene(string model) => PngCodec.Read(Path.Combine(ReferenceDir(model), "scene.png"));

    private static (JsonElement Json, float[] Features) Reference(string model, string name)
        => (JsonDocument.Parse(File.ReadAllText(Path.Combine(ReferenceDir(model), name + ".json"))).RootElement,
            Env.ReadFloats(Path.Combine(ReferenceDir(model), name + ".f32")));

    private static int[] Ints(JsonElement e, string key) => [.. e.GetProperty(key).EnumerateArray().Select(v => v.GetInt32())];

    private static double[] Doubles(JsonElement e, string key) => [.. e.GetProperty(key).EnumerateArray().Select(v => v.GetDouble())];

    [Fact]
    public async Task Tiny_MatchesTheRemoteCode_OnTheCpu()
    {
        Assert.SkipUnless(Available(TinyDir, "bridge_orig"), "tiny-openvla or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = TinyDir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        Assert.Equal("robot-action", model.Description.Kind);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        await CheckAgainstReference(predictor, TinyDir, "bridge_orig", featureRms: 2e-4, networkRms: 1e-5, exactActions: true);
        await CheckAgainstReference(predictor, TinyDir, "fractal20220817_data", featureRms: 2e-4, networkRms: 1e-5, exactActions: true);
    }

    /// <summary>
    /// A tiny random openvla-v01 (#1807; <c>mk_tiny_openvla.py</c> over openvla-v01-7b's configuration, artifact
    /// <c>models/tiny-openvla-v01-issue-1807.tar.gz</c>): the Vicuna prompt, one SigLIP tower with the two-layer projector and the letterbox
    /// resize strategy (the 640 x 480 scene padded to a square with the mean before the resize).
    /// </summary>
    [Fact]
    public async Task TinyV01_MatchesTheRemoteCode_OnTheCpu()
    {
        Assert.SkipUnless(Available(TinyV01Dir, "bridge_orig"), "tiny-openvla-v01 or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = TinyV01Dir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        await CheckAgainstReference(predictor, TinyV01Dir, "bridge_orig", featureRms: 2e-4, networkRms: 1e-5, exactActions: true);
    }

    /// <summary>openvla/openvla-v01-7b (#1807) on the GPU against the remote code in bfloat16 on CUDA, as <see cref="OpenVla7b_MatchesTheRemoteCode_OnTheGpu"/>.</summary>
    [Fact]
    public async Task OpenVlaV01_MatchesTheRemoteCode_OnTheGpu()
    {
        Assert.SkipUnless(Available(V01Dir, "bridge_orig"), "openvla-v01-7b or its reference not available");
        var gpu = Env.Vulkan();
        Assert.SkipWhen(gpu is null, "no GPU");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = V01Dir, Devices = [gpu!] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        // The bfloat16 reference's projector rows are 3.8 % rel RMS from float32 here (its SigLIP tower alone, without DINOv2's rows to dilute them).
        await CheckAgainstReference(predictor, V01Dir, "bridge_orig", featureRms: 6e-2, networkRms: 6e-2, exactActions: false, float32Rms: 3e-3);
        await CheckAgainstReference(predictor, V01Dir, "fractal20220817_data", featureRms: 6e-2, networkRms: 6e-2, exactActions: false, float32Rms: 3e-3);
    }

    [Fact]
    public async Task Tiny_Package_RoundTrips()
    {
        Assert.SkipUnless(Available(TinyDir, "bridge_orig"), "tiny-openvla or its reference not available");
        string dir = Path.Combine(Path.GetTempPath(), "sl-openvla-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string package = Path.Combine(dir, "tiny-openvla.slm");
            TestHost.Packages.Convert(TinyDir, package, cancellationToken: TestContext.Current.CancellationToken);
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = package, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
            Assert.Equal("robot-action", model.Description.Kind);
            using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
            await CheckAgainstReference(predictor, TinyDir, "bridge_orig", featureRms: 2e-4, networkRms: 1e-5, exactActions: true);
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public async Task Tiny_RejectsBadRequests()
    {
        Assert.SkipUnless(Available(TinyDir, "bridge_orig"), "tiny-openvla or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = TinyDir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        var image = Scene(TinyDir);
        Assert.Equal(["third-person"], predictor.Cameras);
        Assert.Equal(0, predictor.StateDimension);
        Assert.Equal(1, predictor.Horizon);
        Assert.Contains("bridge_orig", predictor.Datasets);
        Assert.Equal(7, predictor.GetActionDimension("bridge_orig"));
        Assert.Throws<ArgumentException>(() => predictor.GetActionDimension());
        var ct = TestContext.Current.CancellationToken;
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = [image], Instruction = "pick up the remote" }, null, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = [image], Instruction = "pick up the remote" },
            new RobotActionOptions { Dataset = "no_such_robot" }, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = [image, image], Instruction = "pick up the remote" },
            new RobotActionOptions { Dataset = "bridge_orig" }, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = [image], Instruction = " " },
            new RobotActionOptions { Dataset = "bridge_orig" }, ct));
    }

    /// <summary>
    /// openvla/openvla-7b on the GPU against the remote code in bfloat16 on CUDA (the precision OpenVLA is deployed in): the same prompt ids, the
    /// projector's rows within bfloat16 noise and the same seven action tokens.
    /// </summary>
    [Fact]
    public async Task OpenVla7b_MatchesTheRemoteCode_OnTheGpu()
    {
        Assert.SkipUnless(Available(RealDir, "bridge_orig"), "openvla-7b or its reference not available");
        var gpu = Env.Vulkan();
        Assert.SkipWhen(gpu is null, "no GPU");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = RealDir, Devices = [gpu!] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        Assert.Equal(7, predictor.GetActionDimension("bridge_orig"));
        await CheckAgainstReference(predictor, RealDir, "bridge_orig", featureRms: 2e-2, networkRms: 2e-2, exactActions: false, float32Rms: 3e-3);
        await CheckAgainstReference(predictor, RealDir, "fractal20220817_data", featureRms: 2e-2, networkRms: 2e-2, exactActions: false, float32Rms: 3e-3);
    }

    private static async Task CheckAgainstReference(IRobotActionPredictor predictor, string modelDir, string name, double featureRms, double networkRms, bool exactActions, double float32Rms = 1e-3)
    {
        var (reference, features) = Reference(modelDir, name);
        var client = Assert.IsType<OpenVlaActionPredictor>(predictor);
        string instruction = reference.GetProperty("instruction").GetString()!;
        string dataset = reference.GetProperty("dataset").GetString()!;
        var image = Scene(modelDir);
        Assert.Equal(Ints(reference, "prompt_ids"), client.PromptTokens(instruction));
        string pixelsPath = Path.Combine(ReferenceDir(modelDir), name + ".pixels.f32");
        if (File.Exists(pixelsPath))
        {
            // PrismaticImageProcessor: a Pillow resize to 224², ToTensor and each tower's Normalize. The shared resize is Pillow's fixed point bit for
            // bit (#1808; before, 6 of 150,528 values of scene.png landed one 8-bit level apart).
            var expected = Env.ReadFloats(pixelsPath);
            int plane = 3 * 224 * 224;
            var towers = new ProcessedImage[expected.Length / plane];
            for (int tower = 0; tower < towers.Length; tower++)
            {
                var pixels = client.Pixels(image, tower);
                var want = expected[(tower * plane)..((tower + 1) * plane)];
                var (pixelAbs, _, _) = Env.Compare(pixels, want);
                int off = pixels.Where((v, i) => Math.Abs(v - want[i]) > 1e-4).Count();
                TestContext.Current.SendDiagnosticMessage($"openvla {Path.GetFileName(modelDir)}: tower {tower} pixels max abs {pixelAbs:g4}, {off} of {plane} values off");
                if (reference.GetProperty("dtype").GetString() == "float32")
                {
                    // (A bfloat16 reference rounds the planes to bfloat16 before the towers.)
                    Assert.True(pixelAbs < 1e-5, $"tower {tower} pixels max abs {pixelAbs} (an 8-bit level apart)");
                    Assert.Equal(0, off);
                }

                towers[tower] = new ProcessedImage(want, 224, 224, image.Width, image.Height, 1, 1, 0, 0);
            }

            // The network alone, on the reference's own planes.
            var (exactAbs, _, exactRms) = Env.Compare(client.EncodeProcessed(towers, TestContext.Current.CancellationToken), features);
            TestContext.Current.SendDiagnosticMessage($"openvla {Path.GetFileName(modelDir)} {name}: projector rows on the reference pixels max abs {exactAbs:g4}, rel rms {exactRms:g4}");
            Assert.True(exactRms < networkRms, $"projector rows on the reference pixels rel rms {exactRms}");
        }

        var rows = client.EncodeImage(image, TestContext.Current.CancellationToken);
        string float32Path = Path.Combine(ReferenceDir(modelDir), name + ".fp32.f32");
        if (File.Exists(float32Path))
        {
            // The reference's towers and projector in float32 (bfloat16 weights upcast) on its float32 planes.
            var (f32Abs, _, f32Rms) = Env.Compare(rows, Env.ReadFloats(float32Path));
            TestContext.Current.SendDiagnosticMessage($"openvla {Path.GetFileName(modelDir)} {name}: projector rows vs the float32 vision reference max abs {f32Abs:g4}, rel rms {f32Rms:g4}");
            Assert.True(f32Rms < float32Rms, $"projector rows vs the float32 vision reference rel rms {f32Rms}");
        }

        var (maxAbs, _, rms) = Env.Compare(rows, features);
        TestContext.Current.SendDiagnosticMessage($"openvla {Path.GetFileName(modelDir)} {name}: projector rows max abs {maxAbs:g4}, rel rms {rms:g4}");
        Assert.True(rms < featureRms, $"projector rows rel rms {rms}");

        var result = await predictor.PredictAsync(new RobotObservation { Images = [image], Instruction = instruction }, new RobotActionOptions { Dataset = dataset },
            TestContext.Current.CancellationToken);
        var expectedTokens = Ints(reference, "tokens");
        var expectedActions = Doubles(reference, "actions");
        TestContext.Current.SendDiagnosticMessage($"openvla {Path.GetFileName(modelDir)} {name}: tokens [{string.Join(", ", result.Tokens)}] vs [{string.Join(", ", expectedTokens)}], " +
            $"actions [{string.Join(", ", result.Actions.Select(v => v.ToString("g5", System.Globalization.CultureInfo.InvariantCulture)))}]");
        Assert.Equal(dataset, result.Dataset);
        Assert.Equal(1, result.Horizon);
        Assert.Equal(expectedActions.Length, result.Dimension);
        Assert.Equal(expectedTokens, result.Tokens);
        var normalized = Doubles(reference, "normalized_actions");
        for (int i = 0; i < expectedActions.Length; i++)
        {
            Assert.Equal(normalized[i], result.NormalizedActions[i], exactActions ? 1e-6 : 1e-5);
            Assert.Equal(expectedActions[i], result.Action(0)[i], exactActions ? 1e-6 : 1e-5);
        }
    }
}
