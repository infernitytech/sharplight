using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Imaging;
using Sharplight.Robotics;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// MiniVLA (#1911: Prismatic training runs on Qwen2.5-0.5B, <c>Stanford-ILIAD/minivla-*-prismatic</c>) against openvla-mini's own code
/// (<c>tools/vla-reference/reference_minivla.py</c>: load_vla on the training checkpoint, predict_action with greedy decoding; for the VQ models the
/// whole decoded chunk). The references sit in <c>sharplight-reference/</c> of each run folder: <c>&lt;name&gt;.json</c> (prompt ids, action tokens,
/// actions, VQ chunk), <c>&lt;name&gt;.f32</c> (the projector's rows) and <c>&lt;name&gt;.pixels.f32</c> (the towers' planes of the first image);
/// <c>libero_90.cpu</c> is openvla-mini in float32 on the CPU (the checkpoints are float32), <c>libero_90</c> in bfloat16 on CUDA as its LIBERO
/// evaluation runs. The run folders need Qwen2.5's tokenizer files in <c>tokenizer/</c>
/// and the VQ models the VQ-VAE in <c>vq/&lt;name&gt;/</c> (tools/vla-reference/README.md). The tiny random run (<c>mk_tiny_minivla.py</c>: history of
/// two frames, VQ actions) runs on the CPU; the real runs on the CPU and on the GPU against the float32 reference, whose tokens the bfloat16 run
/// shares.
/// Skipped without the runs or their references.
/// </summary>
public class MiniVlaTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string VqDir = Path.Combine(Home, "models/vla/minivla-vq-libero90");
    private static readonly string BinsDir = Path.Combine(Home, "models/vla/minivla-libero90");
    private static readonly string TinyDir = Path.Combine(Home, "models/vla/tiny-minivla");

    private static string ReferenceDir(string model) => Path.Combine(model, "sharplight-reference");

    private static bool Available(string model, string reference)
        => Directory.Exists(Path.Combine(model, "checkpoints")) && Directory.EnumerateFiles(Path.Combine(model, "checkpoints"), "step-*.pt").Any()
           && File.Exists(Path.Combine(ReferenceDir(model), reference + ".json"));

    private static int[] Ints(JsonElement e, string key) => [.. e.GetProperty(key).EnumerateArray().Select(v => v.GetInt32())];

    private static double[] Doubles(JsonElement e, string key) => [.. e.GetProperty(key).EnumerateArray().Select(v => v.GetDouble())];

    [Fact]
    public async Task Tiny_MatchesOpenVlaMini_OnTheCpu()
    {
        Assert.SkipUnless(Available(TinyDir, "libero_90"), "tiny-minivla or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = TinyDir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        Assert.Equal("robot-action", model.Description.Kind);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        await CheckAgainstReference(predictor, TinyDir, "libero_90", featureRms: 1e-5, chunkAbs: 1e-5, exactTokens: true);
    }

    [Fact]
    public async Task Tiny_Package_RoundTrips()
    {
        Assert.SkipUnless(Available(TinyDir, "libero_90"), "tiny-minivla or its reference not available");
        string dir = Path.Combine(Path.GetTempPath(), "sl-minivla-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string package = Path.Combine(dir, "tiny-minivla.slm");
            TestHost.Packages.Convert(TinyDir, package, cancellationToken: TestContext.Current.CancellationToken);
            using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = package, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
            using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
            await CheckAgainstReference(predictor, TinyDir, "libero_90", featureRms: 1e-5, chunkAbs: 1e-5, exactTokens: true);
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public async Task Tiny_RejectsBadRequests()
    {
        Assert.SkipUnless(Available(TinyDir, "libero_90"), "tiny-minivla or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = TinyDir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        Assert.Equal(["third-person t-1", "third-person"], predictor.Cameras);
        Assert.Equal(0, predictor.StateDimension);
        Assert.Equal(8, predictor.Horizon);
        Assert.Equal(["libero_90"], predictor.Datasets);
        Assert.Equal(7, predictor.GetActionDimension());
        var image = PngCodec.Read(Path.Combine(ReferenceDir(TinyDir), "scene.png"));
        var ct = TestContext.Current.CancellationToken;
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = [image], Instruction = "pick up the bowl" }, null, ct));
        await Assert.ThrowsAsync<ArgumentException>(() => predictor.PredictAsync(new RobotObservation { Images = [image, image], Instruction = "pick up the bowl" },
            new RobotActionOptions { Dataset = "bridge_orig" }, ct));
    }

    /// <summary>Stanford-ILIAD/minivla-vq-libero90-prismatic in float32 on the CPU against openvla-mini in float32 on the CPU.</summary>
    [Fact]
    public async Task MiniVlaVq_MatchesOpenVlaMini_OnTheCpu()
    {
        Assert.SkipUnless(Available(VqDir, "libero_90.cpu"), "minivla-vq-libero90 or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = VqDir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        Assert.Equal(8, predictor.Horizon);
        await CheckAgainstReference(predictor, VqDir, "libero_90.cpu", featureRms: 1e-4, chunkAbs: 1e-4, exactTokens: true);
    }

    /// <summary>Stanford-ILIAD/minivla-vq-libero90-prismatic on the GPU against openvla-mini in bfloat16 on CUDA (as its LIBERO evaluation runs).</summary>
    [Fact]
    public async Task MiniVlaVq_MatchesOpenVlaMini_OnTheGpu()
    {
        Assert.SkipUnless(Available(VqDir, "libero_90.cpu") && Available(VqDir, "libero_90"), "the run or its references not available");
        var gpu = Env.Vulkan();
        Assert.SkipWhen(gpu is null, "no GPU");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = VqDir, Devices = [gpu!] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        await CheckAgainstReference(predictor, VqDir, "libero_90.cpu", featureRms: 2e-3, chunkAbs: 1e-4, exactTokens: true);
        var deployed = JsonDocument.Parse(File.ReadAllText(Path.Combine(ReferenceDir(VqDir), "libero_90.json"))).RootElement;
        var cpu = JsonDocument.Parse(File.ReadAllText(Path.Combine(ReferenceDir(VqDir), "libero_90.cpu.json"))).RootElement;
        Assert.Equal(Ints(cpu, "tokens"), Ints(deployed, "tokens"));
    }

    /// <summary>Stanford-ILIAD/minivla-libero90-prismatic (bins over the extra tokens) in float32 on the CPU against openvla-mini in float32 on the CPU.</summary>
    [Fact]
    public async Task MiniVlaBins_MatchesOpenVlaMini_OnTheCpu()
    {
        Assert.SkipUnless(Available(BinsDir, "libero_90.cpu"), "minivla-libero90 or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = BinsDir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        Assert.Equal(1, predictor.Horizon);
        await CheckAgainstReference(predictor, BinsDir, "libero_90.cpu", featureRms: 1e-4, chunkAbs: 1e-6, exactTokens: true);
    }

    /// <summary>Stanford-ILIAD/minivla-libero90-prismatic on the GPU against openvla-mini in bfloat16 on CUDA.</summary>
    [Fact]
    public async Task MiniVlaBins_MatchesOpenVlaMini_OnTheGpu()
    {
        Assert.SkipUnless(Available(BinsDir, "libero_90.cpu") && Available(BinsDir, "libero_90"), "the run or its references not available");
        var gpu = Env.Vulkan();
        Assert.SkipWhen(gpu is null, "no GPU");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = BinsDir, Devices = [gpu!] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        await CheckAgainstReference(predictor, BinsDir, "libero_90.cpu", featureRms: 2e-3, chunkAbs: 1e-6, exactTokens: true);
        var deployed = JsonDocument.Parse(File.ReadAllText(Path.Combine(ReferenceDir(BinsDir), "libero_90.json"))).RootElement;
        var cpu = JsonDocument.Parse(File.ReadAllText(Path.Combine(ReferenceDir(BinsDir), "libero_90.cpu.json"))).RootElement;
        Assert.Equal(Ints(cpu, "tokens"), Ints(deployed, "tokens"));
    }

    /// <summary>
    /// The other VQ runs (#1930) in float32 on the CPU against openvla-mini in float32 on the CPU: minivla-history2-vq-libero90 (two frames),
    /// minivla-wrist-vq-libero90 (third-person + wrist camera) and minivla-vq-bridge (the bridge VQ-VAE, 256 codes). Their folders have the
    /// verified catalog's install layout: Qwen2.5's tokenizer files and the <c>pretrain_vq+…</c> / <c>pretrain_modvq+…</c> folder of
    /// <c>Stanford-ILIAD/pretrain_vq</c> directly in the run folder.
    /// </summary>
    /// <param name="run">The run folder under <c>~/models/vla</c>.</param>
    /// <param name="cameras">The cameras the run names, comma-separated.</param>
    [Theory]
    [InlineData("minivla-history2-vq-libero90", "third-person t-1,third-person")]
    [InlineData("minivla-wrist-vq-libero90", "third-person,wrist")]
    [InlineData("minivla-vq-bridge", "third-person")]
    public async Task OtherVqRuns_MatchOpenVlaMini_OnTheCpu(string run, string cameras)
    {
        string dir = Path.Combine(Home, "models/vla", run);
        Assert.SkipUnless(Available(dir, "reference.cpu"), $"{run} or its reference not available");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = dir, Devices = [Env.Cpu()] }, TestContext.Current.CancellationToken);
        using var predictor = new TaskClientProvider([.. Env.TaskFactories()]).Create<IRobotActionPredictor>(model);
        Assert.Equal(cameras.Split(','), predictor.Cameras);
        Assert.Equal(8, predictor.Horizon);
        await CheckAgainstReference(predictor, dir, "reference.cpu", featureRms: 1e-4, chunkAbs: 1e-4, exactTokens: true);
    }

    private static async Task CheckAgainstReference(IRobotActionPredictor predictor, string modelDir, string name, double featureRms, double chunkAbs, bool exactTokens)
    {
        var ct = TestContext.Current.CancellationToken;
        var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(ReferenceDir(modelDir), name + ".json"))).RootElement;
        var features = Env.ReadFloats(Path.Combine(ReferenceDir(modelDir), name + ".f32"));
        var client = Assert.IsType<OpenVlaActionPredictor>(predictor);
        string instruction = reference.GetProperty("instruction").GetString()!;
        string dataset = reference.GetProperty("dataset").GetString()!;
        var images = reference.GetProperty("images").EnumerateArray().Select(i => PngCodec.Read(Path.Combine(ReferenceDir(modelDir), i.GetString()!))).ToArray();
        Assert.Equal(Ints(reference, "prompt_ids"), client.PromptTokens(instruction));
        string tag = $"minivla {Path.GetFileName(modelDir)} {name}";

        // The towers' planes of the first image (resize-naive: a Pillow bicubic resize to 224², ToTensor, each tower's Normalize).
        var expected = Env.ReadFloats(Path.Combine(ReferenceDir(modelDir), name + ".pixels.f32"));
        int plane = 3 * 224 * 224;
        for (int tower = 0; tower < expected.Length / plane; tower++)
        {
            var (pixelAbs, _, _) = Env.Compare(client.Pixels(images[0], tower), expected[(tower * plane)..((tower + 1) * plane)]);
            TestContext.Current.SendDiagnosticMessage($"{tag}: tower {tower} pixels max abs {pixelAbs:g4}");
            Assert.True(pixelAbs < 1e-5, $"tower {tower} pixels max abs {pixelAbs}");
        }

        var rows = images.SelectMany(image => client.EncodeImage(image, ct)).ToArray();

        var (maxAbs, _, rms) = Env.Compare(rows, features);
        TestContext.Current.SendDiagnosticMessage($"{tag}: projector rows max abs {maxAbs:g4}, rel rms {rms:g4}");
        Assert.True(rms < featureRms, $"projector rows rel rms {rms}");

        var result = await predictor.PredictAsync(new RobotObservation { Images = images, Instruction = instruction }, new RobotActionOptions { Dataset = dataset }, ct);
        var expectedTokens = Ints(reference, "tokens");
        TestContext.Current.SendDiagnosticMessage($"{tag}: tokens [{string.Join(", ", result.Tokens)}] vs [{string.Join(", ", expectedTokens)}], " +
            $"first action [{string.Join(", ", result.Action(0).ToArray().Select(v => v.ToString("g5", System.Globalization.CultureInfo.InvariantCulture)))}]");
        Assert.Equal(dataset, result.Dataset);
        if (exactTokens)
        {
            Assert.Equal(expectedTokens, result.Tokens);
        }

        var actions = Doubles(reference, "actions");
        Assert.Equal(actions.Length, result.Dimension);
        for (int i = 0; i < actions.Length; i++)
        {
            Assert.Equal(actions[i], result.Action(0)[i], chunkAbs);
        }

        if (reference.TryGetProperty("chunk", out var chunk))
        {
            var steps = chunk.EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray();
            var normalized = reference.GetProperty("normalized_chunk").EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray();
            Assert.Equal(steps.Length, result.Horizon);
            double worst = 0;
            for (int s = 0; s < steps.Length; s++)
            {
                for (int i = 0; i < steps[s].Length; i++)
                {
                    worst = Math.Max(worst, Math.Abs(steps[s][i] - result.Action(s)[i]));
                    Assert.Equal(normalized[s][i], result.NormalizedActions[(s * result.Dimension) + i], chunkAbs);
                }
            }

            TestContext.Current.SendDiagnosticMessage($"{tag}: chunk {result.Horizon} x {result.Dimension} max abs {worst:g4}");
            Assert.True(worst < chunkAbs, $"chunk max abs {worst}");
        }
        else
        {
            Assert.Equal(1, result.Horizon);
            var normalized = Doubles(reference, "normalized_actions");
            for (int i = 0; i < normalized.Length; i++)
            {
                Assert.Equal(normalized[i], result.NormalizedActions[i], 1e-6);
            }
        }
    }
}
