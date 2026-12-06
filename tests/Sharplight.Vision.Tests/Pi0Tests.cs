using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Imaging;
using Sharplight.Robotics;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// pi0 (#1805) against LeRobot's own code (<c>tools/vla-reference/reference_pi0.py</c>: <c>PI0Policy.predict_action_chunk</c> with the processors
/// LeRobot builds for the checkpoint, started from the same noise). The references sit in <c>sharplight-reference/</c> of each model folder:
/// <c>&lt;name&gt;.json</c> (instruction, images, state, prompt tokens, normalized and un-normalized actions), <c>&lt;name&gt;.noise.f32</c>,
/// <c>&lt;name&gt;.pixels.f32</c> (the cameras' preprocessed planes) and <c>&lt;name&gt;.image0.f32</c> (the first camera's language-model rows).
/// The tiny random checkpoint (<c>tools/vla-reference/mk_tiny_pi0.py</c>, artifact <c>models/tiny-pi0-issue-1805.tar.gz</c>, extract into
/// <c>~/models/vla</c>) runs on the CPU (float32 reference); <c>lerobot/pi0_libero_finetuned_v044</c> (<c>~/models/vla/pi0-libero</c>, PaliGemma's
/// tokenizer files copied in) on the GPU (float32 CUDA reference). Skipped without the checkpoints or their references.
/// </summary>
public class Pi0Tests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string TinyDir = Path.Combine(Home, "models/vla/tiny-pi0");
    private static readonly string LiberoDir = Path.Combine(Home, "models/vla/pi0-libero");

    private static string ReferenceDir(string model) => Path.Combine(model, "sharplight-reference");

    private static bool Available(string model, string reference)
        => Sharplight.Tests.ModelFiles.IsHfCheckpoint(model) && File.Exists(Path.Combine(ReferenceDir(model), reference + ".json"));

    private static JsonElement Reference(string model, string name)
        => JsonDocument.Parse(File.ReadAllText(Path.Combine(ReferenceDir(model), name + ".json"))).RootElement;

    private static float[] Floats(JsonElement e, string key) => [.. e.GetProperty(key).EnumerateArray().Select(v => v.GetSingle())];

    private static RgbImage[] Images(string model, JsonElement reference)
        => [.. reference.GetProperty("images").EnumerateArray().Select(n => PngCodec.Read(Path.Combine(ReferenceDir(model), n.GetString()!)))];

    [Fact]
    public async Task Tiny_MatchesLeRobot_OnTheCpu()
    {
        Assert.SkipUnless(Available(TinyDir, "libero"), "tiny-pi0 or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = TinyDir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        Assert.Equal("robot-action", model.Description.Kind);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        await CheckAgainstReference(predictor, TinyDir, "libero", pixelAbs: 1e-5, rowsRms: 1e-5, actionAbs: 1e-4);
    }

    [Fact]
    public async Task Tiny_Package_RoundTrips()
    {
        Assert.SkipUnless(Available(TinyDir, "libero"), "tiny-pi0 or its reference not available");
        string dir = Path.Combine(Path.GetTempPath(), "sl-pi0-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string package = Path.Combine(dir, "tiny-pi0.slm");
            TestHost.Packages.Convert(TinyDir, package, cancellationToken: TestContext.Current.CancellationToken);
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = package, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
            Assert.Equal("robot-action", model.Description.Kind);
            using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
            await CheckAgainstReference(predictor, TinyDir, "libero", pixelAbs: 1e-5, rowsRms: 1e-5, actionAbs: 1e-4);
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public async Task Tiny_SeedsTheNoise_AndRejectsBadRequests()
    {
        Assert.SkipUnless(Available(TinyDir, "libero"), "tiny-pi0 or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = TinyDir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        var reference = Reference(TinyDir, "libero");
        var images = Images(TinyDir, reference);
        var state = Floats(reference, "state");
        Assert.Equal(2, predictor.Cameras.Count);
        Assert.Equal(50, predictor.Horizon);
        Assert.Equal(["sharplight/tiny-libero"], predictor.Datasets);
        Assert.Equal(7, predictor.GetActionDimension());
        Assert.Equal(["image", "image2"], predictor.Cameras);
        Assert.Equal(state.Length, predictor.StateDimension);
        var ct = TestContext.Current.CancellationToken;
        var observation = new RobotObservation { Images = images, Instruction = "put the bowl on the plate", State = state };
        var a = await predictor.PredictAsync(observation, new RobotActionOptions { Seed = 7 }, ct);
        var b = await predictor.PredictAsync(observation, new RobotActionOptions { Seed = 7 }, ct);
        var c = await predictor.PredictAsync(observation, new RobotActionOptions { Seed = 8 }, ct);
        Assert.Equal("sharplight/tiny-libero", a.Dataset);
        Assert.Equal(50, a.Horizon);
        Assert.Equal(7, a.Dimension);
        Assert.Equal(a.Actions, b.Actions);
        Assert.NotEqual(a.Actions, c.Actions);
        Assert.Empty(a.Tokens);

        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = [images[0]], Instruction = "x", State = state }, null, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = images, Instruction = " ", State = state }, null, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = images, Instruction = "x", State = state[..3] }, null, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(observation, new RobotActionOptions { Dataset = "no_such_robot" }, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(observation, new RobotActionOptions { InitialNoise = new float[10] }, ct));
    }

    /// <summary>
    /// lerobot/pi0_libero_finetuned_v044 on the GPU against LeRobot in float32 on CUDA from the same noise: the same prompt tokens, the same
    /// preprocessed planes, the first camera's rows and the action chunk within float32 accumulation noise.
    /// </summary>
    [Fact]
    public async Task Pi0Libero_MatchesLeRobot_OnTheGpu()
    {
        Assert.SkipUnless(Available(LiberoDir, "libero"), "pi0-libero or its reference not available");
        var gpu = Env.Vulkan();
        Assert.SkipWhen(gpu is null, "no GPU");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = LiberoDir, Devices = [gpu!] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        Assert.Equal(7, predictor.GetActionDimension());
        await CheckAgainstReference(predictor, LiberoDir, "libero", pixelAbs: 1e-5, rowsRms: 1e-3, actionAbs: 1e-3);

        // Latency of a warm prediction (two cameras, 8 prompt tokens, 10 flow steps).
        var reference = Reference(LiberoDir, "libero");
        var observation = new RobotObservation { Images = Images(LiberoDir, reference), Instruction = "put the bowl on the plate", State = Floats(reference, "state") };
        var watch = System.Diagnostics.Stopwatch.StartNew();
        await predictor.PredictAsync(observation, new RobotActionOptions { Seed = 1 }, TestContext.Current.CancellationToken);
        TestContext.Current.SendDiagnosticMessage($"pi0 pi0-libero: warm prediction {watch.Elapsed.TotalMilliseconds:F1} ms");
    }

    /// <summary>
    /// lerobot/pi0 (the pretrained base, <c>~/models/vla/pi0</c> with PaliGemma's tokenizer files; an older LeRobot config: <c>num_steps</c>,
    /// <c>resize_imgs_with_padding</c>, three cameras, no dataset statistics) loads and predicts on normalized values.
    /// </summary>
    [Fact]
    public async Task Pi0Base_RunsWithoutStatistics_OnTheGpu()
    {
        string dir = Path.Combine(Home, "models/vla/pi0");
        Assert.SkipUnless(Sharplight.Tests.ModelFiles.IsHfCheckpoint(dir) && File.Exists(Path.Combine(dir, "tokenizer.json")), "lerobot/pi0 not available");
        var gpu = Env.Vulkan();
        Assert.SkipWhen(gpu is null, "no GPU");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = dir, Devices = [gpu!] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        Assert.Empty(predictor.Datasets);
        Assert.Equal(3, predictor.Cameras.Count);
        Assert.Equal(6, predictor.GetActionDimension());
        var scene = PngCodec.Read(Path.Combine(ReferenceDir(TinyDir), "scene.png"));
        var result = await predictor.PredictAsync(new RobotObservation { Images = [scene, scene, scene], Instruction = "pick up the cube", State = new float[6] },
            new RobotActionOptions { Seed = 3 }, TestContext.Current.CancellationToken);
        Assert.Equal("", result.Dataset);
        Assert.Equal(50 * 6, result.Actions.Length);
        Assert.Equal(result.NormalizedActions, result.Actions);
        Assert.All(result.Actions, v => Assert.True(float.IsFinite(v) && Math.Abs(v) < 10));
    }

    private static async Task CheckAgainstReference(IRobotActionPredictor predictor, string modelDir, string name, double pixelAbs, double rowsRms, double actionAbs)
    {
        var reference = Reference(modelDir, name);
        var client = Assert.IsType<Pi0ActionPredictor>(predictor);
        var ct = TestContext.Current.CancellationToken;
        string instruction = reference.GetProperty("instruction").GetString()!;
        var images = Images(modelDir, reference);
        Assert.Equal(reference.GetProperty("tokens").EnumerateArray().Select(v => v.GetInt32()), client.PromptTokens(instruction));

        var pixels = Env.ReadFloats(Path.Combine(ReferenceDir(modelDir), name + ".pixels.f32"));
        int plane = pixels.Length / images.Length;
        for (int c = 0; c < images.Length; c++)
        {
            var (abs, _, _) = Env.Compare(client.Pixels(images[c]), pixels[(c * plane)..((c + 1) * plane)]);
            TestContext.Current.SendDiagnosticMessage($"pi0 {Path.GetFileName(modelDir)}: camera {c} pixels max abs {abs:g4}");
            Assert.True(abs < pixelAbs, $"camera {c} pixels max abs {abs}");
        }

        // The tower and projector alone, on the reference's own planes.
        var (rowsAbs, _, rms) = Env.Compare(client.EncodePlanes(pixels[..plane], ct), Env.ReadFloats(Path.Combine(ReferenceDir(modelDir), name + ".image0.f32")));
        TestContext.Current.SendDiagnosticMessage($"pi0 {Path.GetFileName(modelDir)}: camera 0 rows max abs {rowsAbs:g4}, rel rms {rms:g4}");
        Assert.True(rms < rowsRms, $"camera 0 rows rel rms {rms}");

        var noise = Env.ReadFloats(Path.Combine(ReferenceDir(modelDir), name + ".noise.f32"));
        var result = await predictor.PredictAsync(new RobotObservation { Images = images, Instruction = instruction, State = Floats(reference, "state") },
            new RobotActionOptions { InitialNoise = noise }, ct);
        int horizon = reference.GetProperty("horizon").GetInt32();
        int dimension = reference.GetProperty("dimension").GetInt32();
        Assert.Equal(horizon, result.Horizon);
        Assert.Equal(dimension, result.Dimension);
        var (normAbs, _, normRms) = Env.Compare(result.NormalizedActions, Floats(reference, "normalized_actions"));
        var (actAbs, _, actRms) = Env.Compare(result.Actions, Floats(reference, "actions"));
        TestContext.Current.SendDiagnosticMessage($"pi0 {Path.GetFileName(modelDir)}: normalized actions max abs {normAbs:g4} (rel rms {normRms:g4}), " +
            $"actions max abs {actAbs:g4} (rel rms {actRms:g4}); first action [{string.Join(", ", result.Action(0).ToArray().Select(v => v.ToString("g5", System.Globalization.CultureInfo.InvariantCulture)))}]");
        Assert.True(normAbs < actionAbs, $"normalized actions max abs {normAbs}");
        Assert.True(actAbs < actionAbs, $"actions max abs {actAbs}");
    }
}
