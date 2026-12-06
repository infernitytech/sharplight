using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Imaging;
using Sharplight.Robotics;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// OpenVLA-OFT (#1807) against openvla-oft's own inference path (<c>tools/vla-reference/reference_openvla_oft.py</c>: <c>get_vla_action</c> with the
/// L1-regression head and the proprio projector, bidirectional attention as openvla-oft's transformers fork runs it) on images center-cropped by
/// openvla-oft's TensorFlow crop (<c>oft_center_crop.py</c>). The references sit in <c>sharplight-reference/</c> of each model folder: the camera
/// images <c>full.png</c> / <c>wrist.png</c> (openvla-oft's sample LIBERO-Spatial observation) and their crops <c>*.crop.png</c>,
/// <c>&lt;name&gt;.json</c> (prompt ids, state, normalized state, normalized and un-normalized action chunk), <c>&lt;name&gt;.pixels.f32</c>,
/// <c>&lt;name&gt;.image_rows.f32</c> (the projector's rows of both cameras) and <c>&lt;name&gt;.hidden.f32</c> (the rows the action head reads).
/// The tiny random checkpoint (<c>tools/vla-reference/mk_tiny_openvla_oft.py</c>, artifact <c>models/tiny-openvla-oft-issue-1807.tar.gz</c>, extract
/// into <c>~/models/vla</c>) runs on the CPU (float32 reference); <c>moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10</c>
/// (<c>~/models/vla/openvla-oft-libero</c>) on the GPU (bfloat16 CUDA reference, as deployed). Skipped without the checkpoints or their references.
/// </summary>
public class OpenVlaOftTests
{
    private const string Dataset = "libero_spatial_no_noops";

    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string TinyDir = Path.Combine(Home, "models/vla/tiny-openvla-oft");
    private static readonly string LiberoDir = Path.Combine(Home, "models/vla/openvla-oft-libero");

    private static string ReferenceDir(string model) => Path.Combine(model, "sharplight-reference");

    private static bool Available(string model, string name = Dataset)
        => Sharplight.Tests.ModelFiles.IsHfCheckpoint(model) && File.Exists(Path.Combine(ReferenceDir(model), name + ".json"));

    private static JsonElement Reference(string model, string name = Dataset)
        => JsonDocument.Parse(File.ReadAllText(Path.Combine(ReferenceDir(model), name + ".json"))).RootElement;

    private static float[] Floats(string model, string name, string suffix) => Env.ReadFloats(Path.Combine(ReferenceDir(model), name + suffix));

    private static double[] Doubles(JsonElement e, string key) => [.. e.GetProperty(key).EnumerateArray().Select(v => v.GetDouble())];

    private static string[] ImageNames(JsonElement reference) => [.. reference.GetProperty("images").EnumerateArray().Select(n => n.GetString()!)];

    // The uncropped camera images ("full.crop.png" → "full.png").
    private static RgbImage[] Cameras(string model, JsonElement reference)
        => [.. ImageNames(reference).Select(n => PngCodec.Read(Path.Combine(ReferenceDir(model), n.Replace(".crop", "", StringComparison.Ordinal))))];

    [Fact]
    public async Task Tiny_MatchesOpenVlaOft_OnTheCpu()
    {
        Assert.SkipUnless(Available(TinyDir), "tiny-openvla-oft or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = TinyDir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        Assert.Equal("robot-action", model.Description.Kind);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        await CheckAgainstReference(predictor, TinyDir, Dataset, pixelAbs: 1e-5, rowsRms: 1e-5, hiddenRms: 1e-5, actionAbs: 1e-4);
    }

    [Fact]
    public async Task Tiny_Package_RoundTrips()
    {
        Assert.SkipUnless(Available(TinyDir), "tiny-openvla-oft or its reference not available");
        string dir = Path.Combine(Path.GetTempPath(), "sl-openvla-oft-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string package = Path.Combine(dir, "tiny-openvla-oft.slm");
            TestHost.Packages.Convert(TinyDir, package, cancellationToken: TestContext.Current.CancellationToken);
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = package, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
            Assert.Equal("robot-action", model.Description.Kind);
            using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
            await CheckAgainstReference(predictor, TinyDir, Dataset, pixelAbs: 1e-5, rowsRms: 1e-5, hiddenRms: 1e-5, actionAbs: 1e-4);
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public async Task Tiny_RejectsBadRequests()
    {
        Assert.SkipUnless(Available(TinyDir), "tiny-openvla-oft or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = TinyDir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        var reference = Reference(TinyDir);
        var images = Cameras(TinyDir, reference);
        var state = Doubles(reference, "state").Select(v => (float)v).ToArray();
        Assert.Equal(2, predictor.ImageCount);
        Assert.Equal(8, predictor.Horizon);
        Assert.Equal(8, Assert.IsType<OpenVlaOftActionPredictor>(predictor).StateDimension);
        Assert.Equal(["libero_spatial_no_noops", "libero_object_no_noops", "libero_goal_no_noops", "libero_10_no_noops"], predictor.Datasets);
        Assert.Equal(7, predictor.GetActionDimension(Dataset));
        Assert.Throws<ArgumentException>(() => predictor.GetActionDimension());
        var ct = TestContext.Current.CancellationToken;
        var options = new RobotActionOptions { Dataset = Dataset };
        string instruction = reference.GetProperty("instruction").GetString()!;
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = images, Instruction = instruction, State = state }, null, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = [images[0]], Instruction = instruction, State = state }, options, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = images, Instruction = instruction, State = state[..7] }, options, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = images, Instruction = " ", State = state }, options, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = images, Instruction = instruction, State = state },
            new RobotActionOptions { Dataset = "no_such_robot" }, ct));
    }

    /// <summary>
    /// The LIBERO OpenVLA-OFT policy on the GPU against openvla-oft in bfloat16 on CUDA (the precision it is deployed in; the planes are rounded to
    /// bfloat16 there) and, when present, in float32 on the CPU (<c>&lt;dataset&gt;.fp32.*</c>): the same crops, prompt and normalized state, the
    /// image rows and the action head's rows within the weights' half-precision noise, the action chunk within 2 % (bfloat16) / 0.1 % (float32) of
    /// the normalized range. Also logs a warm prediction's latency.
    /// </summary>
    [Fact]
    public async Task OpenVlaOftLibero_MatchesOpenVlaOft_OnTheGpu()
    {
        Assert.SkipUnless(Available(LiberoDir), "openvla-oft-libero or its reference not available");
        var gpu = Env.Vulkan();
        Assert.SkipWhen(gpu is null, "no GPU");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = LiberoDir, Devices = [gpu!] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        await CheckAgainstReference(predictor, LiberoDir, Dataset, pixelAbs: 1e-2, rowsRms: 3e-2, hiddenRms: 5e-2, actionAbs: 4e-2);
        if (Available(LiberoDir, Dataset + ".fp32"))
        {
            await CheckAgainstReference(predictor, LiberoDir, Dataset + ".fp32", pixelAbs: 1e-5, rowsRms: 2e-3, hiddenRms: 2e-3, actionAbs: 2e-3);
        }

        var reference = Reference(LiberoDir);
        var observation = new RobotObservation
        {
            Images = Cameras(LiberoDir, reference),
            Instruction = reference.GetProperty("instruction").GetString()!,
            State = Doubles(reference, "state").Select(v => (float)v).ToArray(),
        };
        var watch = System.Diagnostics.Stopwatch.StartNew();
        await predictor.PredictAsync(observation, new RobotActionOptions { Dataset = Dataset }, TestContext.Current.CancellationToken);
        TestContext.Current.SendDiagnosticMessage($"openvla-oft openvla-oft-libero: warm prediction (2 cameras, chunk of 8 actions) {watch.Elapsed.TotalMilliseconds:F1} ms");
    }

    private static async Task CheckAgainstReference(IRobotActionPredictor predictor, string modelDir, string referenceName, double pixelAbs, double rowsRms, double hiddenRms,
        double actionAbs)
    {
        var ct = TestContext.Current.CancellationToken;
        var reference = Reference(modelDir, referenceName);
        var client = Assert.IsType<OpenVlaOftActionPredictor>(predictor);
        string name = $"{Path.GetFileName(modelDir)} ({reference.GetProperty("dtype").GetString()})";
        string instruction = reference.GetProperty("instruction").GetString()!;
        var cameras = Cameras(modelDir, reference);
        var crops = ImageNames(reference).Select(n => PngCodec.Read(Path.Combine(ReferenceDir(modelDir), n))).ToArray();
        var state = Doubles(reference, "state").Select(v => (float)v).ToArray();

        // openvla-oft's TensorFlow center crop, byte for byte.
        for (int c = 0; c < cameras.Length; c++)
        {
            using var cropped = client.Crop(cameras[c]);
            var got = cropped.Rgb.Span;
            var want = crops[c].Rgb.Span;
            int off = 0;
            for (int i = 0; i < want.Length; i++)
            {
                off += got[i] != want[i] ? 1 : 0;
            }

            TestContext.Current.SendDiagnosticMessage($"openvla-oft {name}: camera {c} crop, {off} of {want.Length} bytes off");
            Assert.Equal(0, off);
        }

        // PrismaticImageProcessor per camera and tower (the planes of camera c are channels 6c .. 6c + 5).
        var pixels = Floats(modelDir, referenceName, ".pixels.f32");
        int plane = 3 * 224 * 224;
        for (int c = 0; c < crops.Length; c++)
        {
            for (int tower = 0; tower < 2; tower++)
            {
                var want = pixels[(((2 * c) + tower) * plane)..((((2 * c) + tower) + 1) * plane)];
                var (abs, _, _) = Env.Compare(client.Encoder.Pixels(crops[c], tower), want);
                TestContext.Current.SendDiagnosticMessage($"openvla-oft {name}: camera {c} tower {tower} pixels max abs {abs:g4}");
                Assert.True(abs < pixelAbs, $"camera {c} tower {tower} pixels max abs {abs}");
            }
        }

        // The image rows of both cameras.
        var expectedRows = Floats(modelDir, referenceName, ".image_rows.f32");
        var rows = crops.SelectMany(image => client.Encoder.Encode(image, ct)).ToArray();
        var (rowsAbs, _, rowsRel) = Env.Compare(rows, expectedRows);
        TestContext.Current.SendDiagnosticMessage($"openvla-oft {name}: image rows max abs {rowsAbs:g4}, rel rms {rowsRel:g4}");
        Assert.True(rowsRel < rowsRms, $"image rows rel rms {rowsRel}");

        // Prompt and state.
        var tokens = client.PromptTokens(instruction);
        Assert.Equal(reference.GetProperty("prompt_ids").EnumerateArray().Select(v => v.GetInt32()).Append(29871), tokens);
        var normalizedState = client.NormalizeState(state, Dataset);
        var expectedState = Doubles(reference, "normalized_state");
        for (int i = 0; i < expectedState.Length; i++)
        {
            Assert.Equal(expectedState[i], normalizedState[i], 1e-6);
        }

        // The language model and the action head on the reference's own image rows.
        var (normalized, hidden) = client.Run(expectedRows, tokens, normalizedState, ct);
        var (hiddenAbs, _, hiddenRel) = Env.Compare(hidden, Floats(modelDir, referenceName, ".hidden.f32"));
        TestContext.Current.SendDiagnosticMessage($"openvla-oft {name}: action-head rows max abs {hiddenAbs:g4}, rel rms {hiddenRel:g4}");
        Assert.True(hiddenRel < hiddenRms, $"action-head rows rel rms {hiddenRel}");
        var expectedNormalized = Doubles(reference, "normalized_actions");
        double worst = expectedNormalized.Select((v, i) => Math.Abs(v - normalized[i])).Max();
        TestContext.Current.SendDiagnosticMessage($"openvla-oft {name}: normalized actions on the reference rows max abs {worst:g4}");
        Assert.True(worst < actionAbs, $"normalized actions max abs {worst}");

        // The whole prediction from the uncropped cameras.
        var result = await predictor.PredictAsync(new RobotObservation { Images = cameras, Instruction = instruction, State = state }, new RobotActionOptions { Dataset = Dataset }, ct);
        Assert.Equal(Dataset, result.Dataset);
        Assert.Equal(reference.GetProperty("chunk").GetInt32(), result.Horizon);
        Assert.Equal(reference.GetProperty("action_dim").GetInt32(), result.Dimension);
        var expectedActions = Doubles(reference, "actions");
        double worstNormalized = expectedNormalized.Select((v, i) => Math.Abs(v - result.NormalizedActions[i])).Max();
        double worstAction = expectedActions.Select((v, i) => Math.Abs(v - result.Actions[i])).Max();
        TestContext.Current.SendDiagnosticMessage($"openvla-oft {name}: prediction normalized max abs {worstNormalized:g4}, actions max abs {worstAction:g4}; first action " +
            $"[{string.Join(", ", result.Action(0).ToArray().Select(v => v.ToString("g5", System.Globalization.CultureInfo.InvariantCulture)))}]");
        Assert.True(worstNormalized < actionAbs, $"normalized actions max abs {worstNormalized}");
        Assert.True(worstAction < actionAbs, $"actions max abs {worstAction}");
    }
}
