using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Imaging;
using Sharplight.Robotics;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;

namespace Sharplight.Vision.Tests;

/// <summary>
/// pi0-FAST (#1906) against LeRobot's own code (<c>tools/vla-reference/reference_pi0_fast.py</c>: <c>PI0FastPolicy.predict_action_chunk</c>, greedy, with
/// the processors LeRobot builds for the checkpoint). The references sit in <c>sharplight-reference/</c> of each model folder: <c>&lt;name&gt;.json</c>
/// (instruction, images, state, prompt text and tokens, generated tokens, normalized and un-normalized actions, a FAST round trip),
/// <c>&lt;name&gt;.pixels.f32</c> and <c>&lt;name&gt;.image0.f32</c>. The tiny random checkpoint (<c>tools/vla-reference/mk_tiny_pi0_fast.py</c>, artifact
/// <c>models/tiny-pi0-fast-issue-1906.tar.gz</c>, extract into <c>~/models/vla</c>) runs on the CPU (float32 reference); <c>lerobot/pi0fast-libero</c>
/// (<c>~/models/vla/pi0fast-libero</c> with PaliGemma's tokenizer files and the FAST tokenizer in <c>action_tokenizer/</c>) on the GPU (float32 CUDA
/// reference). Skipped without the checkpoints or their references.
/// </summary>
public class Pi0FastTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string TinyDir = Path.Combine(Home, "models/vla/tiny-pi0-fast");
    private static readonly string LiberoDir = Path.Combine(Home, "models/vla/pi0fast-libero");

    private static string ReferenceDir(string model) => Path.Combine(model, "sharplight-reference");

    private static bool Available(string model, string reference)
        => Sharplight.Tests.ModelFiles.IsHfCheckpoint(model) && File.Exists(Path.Combine(ReferenceDir(model), reference + ".json"));

    private static JsonElement Reference(string model, string name)
        => JsonDocument.Parse(File.ReadAllText(Path.Combine(ReferenceDir(model), name + ".json"))).RootElement;

    private static float[] Floats(JsonElement e, string key) => [.. e.GetProperty(key).EnumerateArray().Select(v => v.GetSingle())];

    private static int[] Ints(JsonElement e, string key) => [.. e.GetProperty(key).EnumerateArray().Select(v => v.GetInt32())];

    private static RgbImage[] Images(string model, JsonElement reference)
        => [.. reference.GetProperty("images").EnumerateArray().Select(n => PngCodec.Read(Path.Combine(ReferenceDir(model), n.GetString()!)))];

    [Fact]
    public async Task Tiny_MatchesLeRobot_OnTheCpu()
    {
        Assert.SkipUnless(Available(TinyDir, "libero"), "tiny-pi0-fast or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = TinyDir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        Assert.Equal("robot-action", model.Description.Kind);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        await CheckAgainstReference(predictor, TinyDir, "libero", rowsRms: 1e-5, actionAbs: 1e-4);
    }

    /// <summary>The tiny checkpoint on the GPU (the prefix's bidirectional block and the decoding steps through the GPU kernels).</summary>
    [Fact]
    public async Task Tiny_MatchesLeRobot_OnTheGpu()
    {
        Assert.SkipUnless(Available(TinyDir, "libero"), "tiny-pi0-fast or its reference not available");
        var gpu = Env.Vulkan();
        Assert.SkipWhen(gpu is null, "no GPU");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = TinyDir, Devices = [gpu!] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        await CheckAgainstReference(predictor, TinyDir, "libero", rowsRms: 1e-4, actionAbs: 1e-4);
    }

    [Fact]
    public async Task Tiny_Package_RoundTrips()
    {
        Assert.SkipUnless(Available(TinyDir, "libero"), "tiny-pi0-fast or its reference not available");
        string dir = Path.Combine(Path.GetTempPath(), "sl-pi0fast-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string package = Path.Combine(dir, "tiny-pi0-fast.slm");
            TestHost.Packages.Convert(TinyDir, package, cancellationToken: TestContext.Current.CancellationToken);
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = package, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
            Assert.Equal("robot-action", model.Description.Kind);
            using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
            await CheckAgainstReference(predictor, TinyDir, "libero", rowsRms: 1e-5, actionAbs: 1e-4);
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public async Task Tiny_Describes_AndRejectsBadRequests()
    {
        Assert.SkipUnless(Available(TinyDir, "libero"), "tiny-pi0-fast or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = TinyDir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        var reference = Reference(TinyDir, "libero");
        var images = Images(TinyDir, reference);
        var state = Floats(reference, "state");
        Assert.Equal(["image", "image2"], predictor.Cameras);
        Assert.Equal(10, predictor.Horizon);
        Assert.Equal(["sharplight/tiny-libero"], predictor.Datasets);
        Assert.Equal(7, predictor.GetActionDimension());
        Assert.Equal(8, predictor.StateDimension);
        var ct = TestContext.Current.CancellationToken;
        var observation = new RobotObservation { Images = images, Instruction = "put the bowl on the plate", State = state };
        var a = await predictor.PredictAsync(observation, null, ct);
        var b = await predictor.PredictAsync(observation, new RobotActionOptions { Seed = 3 }, ct);
        Assert.Equal(a.Actions, b.Actions);                                   // greedy: the seed changes nothing
        Assert.Equal(Ints(reference, "generated"), a.Tokens);

        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = [images[0]], Instruction = "x", State = state }, null, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = images, Instruction = " ", State = state }, null, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = images, Instruction = "x", State = state[..3] }, null, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(observation, new RobotActionOptions { Dataset = "no_such_robot" }, ct));
    }

    /// <summary>The prompt text (discretized state) and the FAST detokenization of LeRobot's own token sequences, without running the model.</summary>
    [Fact]
    public void PromptAndFastDetokenization_MatchLeRobot()
    {
        Assert.SkipUnless(Available(TinyDir, "libero"), "tiny-pi0-fast or its reference not available");
        foreach (string dir in new[] { TinyDir, LiberoDir }.Where(d => Available(d, "libero")))
        {
            var reference = Reference(dir, "libero");
            Assert.Equal(reference.GetProperty("prompt").GetString(),
                Pi0FastActionPredictor.PromptText(reference.GetProperty("instruction").GetString()!, Floats(reference, "normalized_state")));
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = dir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
            using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
            var client = Assert.IsType<Pi0FastActionPredictor>(predictor);
            var (abs, _, _) = Env.Compare(client.Detokenize(Ints(reference, "fast_tokens")), Floats(reference, "fast_actions"));
            TestContext.Current.SendDiagnosticMessage($"pi0-FAST {Path.GetFileName(dir)}: FAST round trip max abs {abs:g4}");
            Assert.True(abs < 1e-6, $"FAST round trip max abs {abs}");
            var (genAbs, _, _) = Env.Compare(client.Detokenize(Ints(reference, "generated")), Floats(reference, "normalized_actions"));
            Assert.True(genAbs < 1e-6, $"generated tokens' chunk max abs {genAbs}");
            if (dir == LiberoDir)
            {
                // jadechoghari/tokenizer-lib-mean holds raw-alphabet tokens (ids 0, 5: their own UTF-8 bytes) beside byte-level ones (300 is a lone
                // continuation byte: U+FFFD), as the tokenizers library decodes them: [0, 5, 65533, 203, 204, 203, 202] + min_token (-203).
                Assert.Equal(new[] { 0, 5, 65533, 203, 204, 203, 202 }.Select(v => v - 203), client.Fast.Coefficients([0, 5, 300, 601]));
                Assert.Null(client.Fast.Coefficients([4, -1]));
            }
        }

        // Prompt details: Python's strip, underscores and newlines as spaces, the bins at and beyond the ends of [-1, 1].
        Assert.Equal("Task: pick up the cube, State: -1 0 127 128 254 255 255;\n",
            Pi0FastActionPredictor.PromptText("  pick_up\nthe cube \n", [-1.5f, -1f, -0.0001f, 0f, 0.99f, 0.9921875f, 7f]));
    }

    /// <summary>
    /// lerobot/pi0fast-libero on the GPU against LeRobot in float32 on CUDA: the same prompt tokens, the same preprocessed planes, the first camera's
    /// rows within float32 accumulation noise, the same generated tokens, hence the same chunk.
    /// </summary>
    [Fact]
    public async Task Pi0FastLibero_MatchesLeRobot_OnTheGpu()
    {
        Assert.SkipUnless(Available(LiberoDir, "libero"), "pi0fast-libero or its reference not available");
        var gpu = Env.Vulkan();
        Assert.SkipWhen(gpu is null, "no GPU");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = LiberoDir, Devices = [gpu!] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        Assert.Equal(7, predictor.GetActionDimension());
        Assert.Equal(8, predictor.StateDimension);
        Assert.Equal(10, predictor.Horizon);
        await CheckAgainstReference(predictor, LiberoDir, "libero", rowsRms: 1e-3, actionAbs: 1e-4);

        // Latency of a warm prediction (two cameras, 44 prompt tokens, 22 generated tokens).
        var reference = Reference(LiberoDir, "libero");
        var observation = new RobotObservation { Images = Images(LiberoDir, reference), Instruction = "put the bowl on the plate", State = Floats(reference, "state") };
        var watch = System.Diagnostics.Stopwatch.StartNew();
        var result = await predictor.PredictAsync(observation, null, TestContext.Current.CancellationToken);
        TestContext.Current.SendDiagnosticMessage($"pi0-FAST pi0fast-libero: warm prediction {watch.Elapsed.TotalMilliseconds:F1} ms ({result.Tokens.Length} tokens)");
    }

    /// <summary>
    /// lerobot/pi0fast-libero on the GPU with an f16 KV cache (the default load's f32 cache: <see cref="Pi0FastLibero_MatchesLeRobot_OnTheGpu"/>),
    /// at Strict and Full matrix precision: the same generated tokens as LeRobot in float32. Regression (#1926): on CUDA the prefix pass read query
    /// rows that <c>rope_qkv</c> had stored as f16 for the plain attention launch as f32 rows.
    /// </summary>
    [Theory]
    [InlineData(MatrixPrecision.Strict)]
    [InlineData(MatrixPrecision.Full)]
    public async Task Pi0FastLibero_F16KvCache_MatchesLeRobot_OnTheGpu(MatrixPrecision precision)
    {
        Assert.SkipUnless(Available(LiberoDir, "libero"), "pi0fast-libero or its reference not available");
        var gpu = Env.Vulkan();
        Assert.SkipWhen(gpu is null, "no GPU");
        var options = new TaskLoadOptions { ModelPath = LiberoDir, Devices = [gpu!], KvCacheType = DataType.F16, MatrixPrecision = precision };
        using var model = TaskModel.Load(TestHost.Loader, options, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        await CheckAgainstReference(predictor, LiberoDir, "libero", rowsRms: 1e-3, actionAbs: 1e-4);
    }

    /// <summary>
    /// lerobot/pi0fast-base (the pretrained base, f32: three cameras, a 32-value state, 50 x 32 actions, no dataset statistics; the FAST tokenizer
    /// lerobot/fast-action-tokenizer in the folder <c>~/models/vla/fast-action-tokenizer</c> beside the policy's, as a catalog install puts it) on the GPU
    /// against LeRobot in float32 on CUDA, on normalized values.
    /// </summary>
    [Fact]
    public async Task Pi0FastBase_MatchesLeRobot_OnTheGpu()
    {
        string dir = Path.Combine(Home, "models/vla/pi0fast-base");
        Assert.SkipUnless(Available(dir, "base"), "pi0fast-base or its reference not available");
        var gpu = Env.Vulkan();
        Assert.SkipWhen(gpu is null, "no GPU");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = dir, Devices = [gpu!] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        Assert.Empty(predictor.Datasets);
        Assert.Equal(["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"], predictor.Cameras);
        Assert.Equal(32, predictor.StateDimension);
        Assert.Equal(32, predictor.GetActionDimension());
        Assert.Equal(50, predictor.Horizon);
        await CheckAgainstReference(predictor, dir, "base", rowsRms: 1e-3, actionAbs: 1e-4);
    }

    private static async Task CheckAgainstReference(IRobotActionPredictor predictor, string modelDir, string name, double rowsRms, double actionAbs)
    {
        var reference = Reference(modelDir, name);
        var client = Assert.IsType<Pi0FastActionPredictor>(predictor);
        var ct = TestContext.Current.CancellationToken;
        string instruction = reference.GetProperty("instruction").GetString()!;
        var images = Images(modelDir, reference);
        Assert.Equal(Ints(reference, "tokens"), client.PromptTokens(instruction, Floats(reference, "normalized_state")));

        var pixels = Env.ReadFloats(Path.Combine(ReferenceDir(modelDir), name + ".pixels.f32"));
        int plane = pixels.Length / images.Length;
        for (int c = 0; c < images.Length; c++)
        {
            var (abs, _, _) = Env.Compare(client.Pixels(images[c]), pixels[(c * plane)..((c + 1) * plane)]);
            Assert.True(abs < 1e-5, $"camera {c} pixels max abs {abs}");
        }

        var (rowsAbs, _, rms) = Env.Compare(client.EncodePlanes(pixels[..plane], ct), Env.ReadFloats(Path.Combine(ReferenceDir(modelDir), name + ".image0.f32")));
        TestContext.Current.SendDiagnosticMessage($"pi0-FAST {Path.GetFileName(modelDir)}: camera 0 rows max abs {rowsAbs:g4}, rel rms {rms:g4}");
        Assert.True(rms < rowsRms, $"camera 0 rows rel rms {rms}");

        var result = await predictor.PredictAsync(new RobotObservation { Images = images, Instruction = instruction, State = Floats(reference, "state") }, null, ct);
        Assert.Equal(Ints(reference, "generated"), result.Tokens);
        Assert.Equal(reference.GetProperty("horizon").GetInt32(), result.Horizon);
        Assert.Equal(reference.GetProperty("dimension").GetInt32(), result.Dimension);
        var (normAbs, _, _) = Env.Compare(result.NormalizedActions, Floats(reference, "normalized_actions"));
        var (actAbs, _, _) = Env.Compare(result.Actions, Floats(reference, "actions"));
        TestContext.Current.SendDiagnosticMessage($"pi0-FAST {Path.GetFileName(modelDir)}: {result.Tokens.Length} tokens, normalized actions max abs {normAbs:g4}, actions max abs {actAbs:g4}");
        Assert.True(normAbs < actionAbs, $"normalized actions max abs {normAbs}");
        Assert.True(actAbs < actionAbs, $"actions max abs {actAbs}");
    }
}
