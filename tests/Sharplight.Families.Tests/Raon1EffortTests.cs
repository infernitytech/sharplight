using System.Text.Json;
using Sharplight.Cpu;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Per-request reasoning effort of Raon-1 mini (#124): the steering vectors of the tiny checkpoint (<c>TINY_SEED=1 TINY_STEERING=1
/// tools/mk_tiny_raon1.py</c>, layers 2 and 4, alphas low 1.0 / medium 0.7 / high 0.5 (default) / xhigh 0.2 / max 0, none = thinking off 0.1)
/// scale by each request's effort. Greedy ids match KRAFTON's remote code (<c>tools/raon1_effort_reference.py</c>, which writes
/// <c>reference_efforts.json</c>) at every effort, and requests with different efforts decoded together, or one after the other in one engine
/// (where a prefix cache must not hand one effort's KV to another), equal single-sequence runs.
/// </summary>
public class Raon1EffortTests
{
    private static readonly string Model = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "tiny-random-raon1-mini-steer");

    /// <summary>A step whose reference top-2 margin is below this may take the runner-up (then the comparison stops there).</summary>
    private const float NearTie = 0.01f;

    /// <summary>The efforts of the reference file; "default" is a request without an effort.</summary>
    private static readonly string[] Efforts = ["default", "none", "low", "medium", "high", "xhigh", "max"];

    /// <summary>The CPU and Vulkan.</summary>
    public static TheoryData<bool> Providers() => [false, true];

    [Theory]
    [MemberData(nameof(Providers))]
    public async Task Efforts_match_the_remote_code_batched_and_alone(bool vulkan)
    {
        var reference = Reference();
        using var device = OpenDevice(vulkan);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = Model, Devices = [new DeviceSlot { Device = device }], ContextLength = 128, MaxBatchTokens = 16 }, cancellationToken: TestContext.Current.CancellationToken));
        Assert.NotNull(model.ReasoningEfforts);
        Assert.Equal("high", model.ReasoningEfforts.Default);
        foreach (string effort in Efforts)
        {
            Assert.True(model.ReasoningEfforts.TryGetScale(Effort(effort), out float scale));
            Assert.Equal(reference.Efforts[effort].Alpha, scale, 6);
        }

        var ct = TestContext.Current.CancellationToken;
        // One after the other through one single-slot engine: every request finds the previous one's context in the slot.
        var alone = await Generate(model, model.CreateBatchDecoder(slots: 1), reference.PromptIds, Efforts, ct);
        // All together, twice through one engine (the second wave in reverse order, so cached blocks and slots meet other efforts).
        using var batched = new InferenceEngine(model.CreateBatchDecoder(slots: Efforts.Length), model.Tokenizer, new EngineOptions());
        var together = await Generate(batched, reference.PromptIds, Efforts, ct);
        var again = await Generate(batched, reference.PromptIds, [.. Efforts.Reverse()], ct);
        for (int i = 0; i < Efforts.Length; i++)
        {
            string effort = Efforts[i];
            Assert.Equal(alone[i], together[i]);
            Assert.Equal(alone[i], again[Efforts.Length - 1 - i]);
            AssertMatchesReference(effort, reference.Efforts[effort], alone[i]);
        }

        Assert.Equal(alone[0], alone[Array.IndexOf(Efforts, "high")]);
    }

    [Fact]
    public void Sessions_take_the_effort_of_the_generation_options()
    {
        var reference = Reference();
        using var device = OpenDevice(vulkan: false);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = Model, Devices = [new DeviceSlot { Device = device }], ContextLength = 128, MaxBatchTokens = 16 }, cancellationToken: TestContext.Current.CancellationToken));
        using var session = model.CreateSession();
        var generator = new Generator(session, model.Tokenizer);
        foreach (string effort in new[] { "low", "default", "none" })
        {
            session.Reset();
            var options = new TextGenerationOptions { MaxTokens = 24, StopAtEog = false, Sampling = SamplingOptions.Greedy, ReasoningEffort = Effort(effort) };
            int[] ids = [.. generator.Generate(reference.PromptIds, options).Where(t => t.Id >= 0).Select(t => t.Id)];
            AssertMatchesReference(effort, reference.Efforts[effort], ids);
        }

        Assert.Throws<ArgumentException>(() => generator.Generate(reference.PromptIds, new TextGenerationOptions { ReasoningEffort = "minimal" }).ToList());
    }

    [Fact]
    public async Task Packages_keep_the_efforts()
    {
        var reference = Reference();
        using var device = OpenDevice(vulkan: false);
        var options = new LlmLoadOptions { Devices = [new DeviceSlot { Device = device }], ContextLength = 128, MaxBatchTokens = 16 };
        string path = Path.Combine(Path.GetTempPath(), $"raon1-steer-{Guid.NewGuid():N}.slm");
        try
        {
            options.ModelPath = Model;
            using (var source = new LlmModel(TaskModel.Load(TestHost.Loader, options, cancellationToken: TestContext.Current.CancellationToken)))
            {
                Package.ModelPackage.Save(path, source.Definition, [], cancellationToken: TestContext.Current.CancellationToken);
            }

            options.ModelPath = path;
            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, options, cancellationToken: TestContext.Current.CancellationToken));
            Assert.Equal(["none", "low", "medium", "high", "xhigh", "max"], model.ReasoningEfforts!.Names);
            Assert.Equal("high", model.ReasoningEfforts.Default);
            var ct = TestContext.Current.CancellationToken;
            var ids = await Generate(model, model.CreateBatchDecoder(slots: 2), reference.PromptIds, ["low", "xhigh"], ct);
            AssertMatchesReference("low", reference.Efforts["low"], ids[0]);
            AssertMatchesReference("xhigh", reference.Efforts["xhigh"], ids[1]);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Unknown_efforts_are_rejected()
    {
        Assert.SkipUnless(Directory.Exists(Model), $"{Model} not present");
        using var device = OpenDevice(vulkan: false);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = Model, Devices = [new DeviceSlot { Device = device }], ContextLength = 64, MaxBatchTokens = 16 }, cancellationToken: TestContext.Current.CancellationToken));
        using var engine = new InferenceEngine(model.CreateBatchDecoder(slots: 1), model.Tokenizer, new EngineOptions());
        var e = Assert.Throws<EngineException>(() => engine.Submit(new GenerationRequest { PromptTokens = new int[] { 682, 9920 }, ReasoningEffort = "minimal" }, TestContext.Current.CancellationToken));
        Assert.Equal("invalid_request", e.Code);
        Assert.Contains("xhigh", e.Message, StringComparison.Ordinal);
    }

    private static string? Effort(string effort) => effort == "default" ? null : effort;

    /// <summary>The engine's ids equal the reference's up to its first near-tie, where either of the top two may follow.</summary>
    private static void AssertMatchesReference(string effort, EffortReference reference, int[] ids)
    {
        Assert.Equal(reference.Ids.Length, ids.Length);
        for (int i = 0; i < ids.Length; i++)
        {
            if (ids[i] != reference.Ids[i])
            {
                Assert.True(reference.Margins[i] < NearTie, $"{effort}: token {i} is {ids[i]}, the remote code's {reference.Ids[i]} (margin {reference.Margins[i]:F4})");
                return;
            }
        }
    }

    private static async Task<int[][]> Generate(LlmModel model, IBatchDecoder decoder, int[] prompt, string[] efforts, CancellationToken ct)
    {
        using var engine = new InferenceEngine(decoder, model.Tokenizer, new EngineOptions());
        var ids = new int[efforts.Length][];
        for (int i = 0; i < efforts.Length; i++)
        {
            ids[i] = (await Generate(engine, prompt, [efforts[i]], ct))[0];
        }

        return ids;
    }

    private static async Task<int[][]> Generate(InferenceEngine engine, int[] prompt, string[] efforts, CancellationToken ct)
    {
        var handles = efforts.Select(effort => engine.Submit(new GenerationRequest
        {
            PromptTokens = prompt, MaxTokens = 24, StopAtEog = false, Logprobs = true, Sampling = SamplingOptions.Greedy, ReasoningEffort = Effort(effort),
        }, ct)).ToList();
        var results = await Task.WhenAll(handles.Select(h => h.CompleteAsync(ct)));
        foreach (var r in results)
        {
            Assert.Null(r.Failure);
        }

        return [.. results.Select(r => r.Logprobs.Select(l => l.Id).ToArray())];
    }

    private sealed record EffortReference(int[] Ids, float[] Margins, float Alpha);

    private sealed record References(int[] PromptIds, Dictionary<string, EffortReference> Efforts);

    private static References Reference()
    {
        string file = Path.Combine(Model, "reference_efforts.json");
        Assert.SkipUnless(File.Exists(file), $"{file} not present (tools/raon1_effort_reference.py)");
        using var doc = JsonDocument.Parse(File.ReadAllText(file));
        var root = doc.RootElement;
        var efforts = new Dictionary<string, EffortReference>(StringComparer.Ordinal);
        foreach (var e in root.GetProperty("efforts").EnumerateObject())
        {
            efforts[e.Name] = new EffortReference(
                [.. e.Value.GetProperty("ids").EnumerateArray().Select(v => v.GetInt32())],
                [.. e.Value.GetProperty("margins").EnumerateArray().Select(v => v.GetSingle())],
                e.Value.GetProperty("alpha").GetSingle());
        }

        return new References([.. root.GetProperty("prompt_ids").EnumerateArray().Select(v => v.GetInt32())], efforts);
    }

    private static IComputeDevice OpenDevice(bool vulkan)
    {
        if (!vulkan)
        {
            var cpu = new CpuProvider();
            return cpu.OpenDevice(cpu.GetDevices()[0]);
        }

        var p = new VulkanProvider();
        Assert.SkipUnless(p.CheckAvailability().IsAvailable, "Vulkan is not available");
        var devs = p.GetDevices();
        var dev = devs.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devs.FirstOrDefault();
        Assert.SkipWhen(dev is null, "no Vulkan device");
        return p.OpenDevice(dev!);
    }
}
