using System.Globalization;
using System.Text;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Phone limits (#990): phone-size GGUF models compiled for the Android Adreno profile (<c>vulkan:android-adreno</c>, a 1 GiB
/// <c>maxMemoryAllocationSize</c> without sparse binding) at long contexts and several slots, paged and contiguous KV, automatic and
/// large rows per pass. No device is needed: the profile device lowers each segment like a phone's driver would get it, and its
/// compile-only segments list the buffers a phone would allocate (<see cref="CompileOnlySegment.Buffers"/>). Weights above the limit
/// are split (#747); states (each layer's K or V cache, every slot in one buffer) and the activation arena are one allocation each,
/// so the report lists those that exceed the limit. The automatic rows per pass must keep the arena within it (#766).
/// </summary>
/// <remarks>
/// Models (skipped when absent): <c>~/models/gguf/Llama-3.2-3B/Llama-3.2-3B-Instruct-Q4_K_M.gguf</c>,
/// <c>Qwen3-4B/Qwen3-4B-Q4_K_M.gguf</c>, <c>gemma-3-1b/gemma-3-1b-it-Q4_K_M.gguf</c> (bartowski / Qwen / unsloth on the Hub).
/// The measured table and the decision (states are not split) are in docs/hardware.md ("Activations and states are not split").
/// </remarks>
[Collection(WindowKvPrecompileCollection.Name)]
public sealed class PhoneAllocationLimitTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf");

    /// <summary>
    /// Rows per pass: automatic (bounded by the largest buffer, #766) and explicit ones up to the last where every model's arena fits;
    /// 8192 rows exceed 1 GiB for Llama-3.2-3B and Qwen3-4B and fail at compile time (<see cref="ExplicitRowsAboveTheLimitFailClearly"/>).
    /// </summary>
    private static readonly int[] s_batchTokens = [0, 2048, 4096];

    /// <summary>More memory than a phone has (16 GiB of RAM shared with the system).</summary>
    private const long PhoneMemory = 16L << 30;

    public static TheoryData<string> Cases() => new("Llama-3.2-3B/Llama-3.2-3B-Instruct-Q4_K_M.gguf", "Qwen3-4B/Qwen3-4B-Q4_K_M.gguf", "gemma-3-1b/gemma-3-1b-it-Q4_K_M.gguf");

    /// <summary>
    /// The largest state and arena of every configuration (32K / 128K context, 1 / 4 / 8 slots, paged / contiguous KV, automatic / 4096 rows)
    /// against the profile's largest allocation. The profile has the optional f16 feature (Adreno 6xx-8xx have it); without it the KV
    /// caches and the arena measured the same (the caches are f16 either way).
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void BuffersAgainstThePhoneAllocationLimit(string name)
    {
        string path = Path.Combine(Models, name);
        Assert.SkipUnless(File.Exists(path), $"{path} not present.");
        var provider = new VulkanProvider();
        var known = new KnownDeviceOptions();
        known.OptionalFeatures.Add(DeviceFeatures.Float16);

        var profile = provider.CreateKnownProfile("android-adreno", known);
        using var device = new VulkanProfileDevice(profile, new DeviceOptions());
        long limit = ((IComputeDevice)device).LargestWeightBuffer;
        Assert.Equal(VulkanMobileProfiles.BaselineMaxAllocation, limit);

        var report = new StringBuilder();
        report.AppendLine(CultureInfo.InvariantCulture, $"{Path.GetFileName(name)} on {profile.Name} (f16), largest allocation {Mib(limit)}");
        report.AppendLine("| context | rows/pass | slots | KV | largest state | states > limit | all states | arena | fits |");
        report.AppendLine("| --- | --- | --- | --- | --- | --- | --- | --- | --- |");
        var autoArenaOverLimit = new List<string>();
        var smallOverLimit = new List<string>();
        var automaticRows = new SortedSet<string>(StringComparer.Ordinal);
        foreach (int context in new[] { 32768, 131072 })
        {
            foreach (int batchTokens in s_batchTokens)
            {
                var log = new List<string>();
                using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
                {
                    ModelPath = path,
                    Devices = [new DeviceSlot { Device = device }],
                    ContextLength = context,
                    MaxBatchTokens = batchTokens,
                    DeviceReserveBytes = 0,
                    Log = log.Add,
                }, cancellationToken: TestContext.Current.CancellationToken));
                foreach (int slots in new[] { 1, 4, 8 })
                {
                    foreach (bool paged in new[] { true, false })
                    {
                        // As the hosts serve (and precompile): a multi-sequence decoder also for one slot; null = the paged pool of every slot's
                        // full context, 0 = contiguous rows per slot.
                        using var decoder = model.CreateBatchDecoder(slots, context, null, null, paged ? null : 0, 0, null, false, singleSlotSession: false);
                        var buffers = Buffers(decoder);
                        var states = buffers.Where(b => b.Kind == BufferKind.State).ToList();
                        long arena = buffers.Where(b => b.Kind == BufferKind.Activations).Select(b => b.Bytes).DefaultIfEmpty().Max();
                        var largest = states.MaxBy(b => b.Bytes);
                        int over = states.Count(b => b.Bytes > limit);
                        long allStates = states.Sum(b => b.Bytes);
                        bool isPaged = decoder is MultiSequenceDecoder { KvBlockSize: > 0 };
                        bool fits = over == 0 && arena <= limit && buffers.All(b => b.Bytes <= limit || b.Kind == BufferKind.Weight);
                        report.AppendLine(CultureInfo.InvariantCulture,
                            $"| {context / 1024}K | {model.BatchTokens}{(batchTokens == 0 ? " (auto)" : "")} | {slots} | {(isPaged ? "paged" : "contiguous")} | "
                            + $"{(largest is null ? "-" : $"{Mib(largest.Bytes)} ({largest.Name})")} | {over} of {states.Count} | {Mib(allStates)} | {Mib(arena)} | {(fits ? "yes" : "**no**")} |");
                        automaticRows.UnionWith(log.Where(l => batchTokens == 0 && l.StartsWith("Rows per forward pass", StringComparison.Ordinal)).Select(l => $"{context / 1024}K: {l}"));
                        // A layer's cache above the limit holds 1 GiB+ alone, so all caches together exceed any phone's memory (#990's decision:
                        // states are not split; the device's memory budget refuses such configurations first).
                        if (over > 0 && allStates < PhoneMemory)
                        {
                            smallOverLimit.Add($"{context} context, {slots} slots: a state above the limit with only {Mib(allStates)} of states");
                        }

                        if (batchTokens == 0 && arena > limit)
                        {
                            autoArenaOverLimit.Add($"{context} context, {slots} slots: arena {Mib(arena)}");
                        }

                        Assert.All(buffers.Where(b => b.Kind == BufferKind.Weight), b => Assert.True(b.Bytes <= limit, $"weight {b.Name} {Mib(b.Bytes)} not split"));
                    }
                }
            }
        }

        report.AppendLine(string.Join("\n", automaticRows));
        TestContext.Current.TestOutputHelper?.WriteLine(report.ToString());
        Assert.True(smallOverLimit.Count == 0, string.Join("\n", smallOverLimit));
        Assert.True(autoArenaOverLimit.Count == 0, "the automatic rows per pass exceed the largest allocation:\n" + string.Join("\n", autoArenaOverLimit));
        // The arena estimate tracks the lowered arena (#1153): the automatic choice is the automatic maximum, not the 512 floor.
        Assert.All(automaticRows, l => Assert.Contains($"Rows per forward pass: {LlmModel.AutomaticMaxBatchTokens} ", l, StringComparison.Ordinal));
    }

    /// <summary>
    /// An explicit 8192 rows per pass (#1154): the arena of Llama-3.2-3B / Qwen3-4B (1.12 / 1.20 GiB) exceeds the profile's 1 GiB largest
    /// allocation, so compiling fails with an error naming the rows per pass and the largest that fits (4096); Gemma 3 1B's 828 MiB fits.
    /// </summary>
    [Theory]
    [InlineData("Llama-3.2-3B/Llama-3.2-3B-Instruct-Q4_K_M.gguf", true)]
    [InlineData("Qwen3-4B/Qwen3-4B-Q4_K_M.gguf", true)]
    [InlineData("gemma-3-1b/gemma-3-1b-it-Q4_K_M.gguf", false)]
    public void ExplicitRowsAboveTheLimitFailClearly(string name, bool exceeds)
    {
        string path = Path.Combine(Models, name);
        Assert.SkipUnless(File.Exists(path), $"{path} not present.");
        var known = new KnownDeviceOptions();
        known.OptionalFeatures.Add(DeviceFeatures.Float16);
        var profile = new VulkanProvider().CreateKnownProfile("android-adreno", known);
        using var device = new VulkanProfileDevice(profile, new DeviceOptions());
        long limit = ((IComputeDevice)device).LargestWeightBuffer;

        void Compile()
        {
            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
            {
                ModelPath = path,
                Devices = [new DeviceSlot { Device = device }],
                ContextLength = 32768,
                MaxBatchTokens = 8192,
                DeviceReserveBytes = 0,
            }, cancellationToken: TestContext.Current.CancellationToken));
            using var decoder = model.CreateBatchDecoder(1, 32768, null, null, null, 0, null, false, singleSlotSession: false);
            long arena = Buffers(decoder).Where(b => b.Kind == BufferKind.Activations).Max(b => b.Bytes);
            Assert.True(arena <= limit, $"arena {Mib(arena)} compiled above the limit");
        }

        if (!exceeds)
        {
            Compile();
            return;
        }

        var error = Assert.Throws<DeviceOutOfMemoryException>(Compile);
        TestContext.Current.TestOutputHelper?.WriteLine(error.Message);
        Assert.Contains("activation arena", error.Message, StringComparison.Ordinal);
        Assert.Contains("at 8192 rows per forward pass", error.Message, StringComparison.Ordinal);
        Assert.Contains("at most 4096 rows per pass", error.Message, StringComparison.Ordinal);
        Assert.Contains("MaxBatchTokens", error.Message, StringComparison.Ordinal);
        Assert.True(error.RequestedBytes > limit && error.RequestedBytes < 2 * limit, Mib(error.RequestedBytes));
    }

    /// <summary>The rows per pass the error names (#1154): halved until the arena, scaled with the rows, is within the limit.</summary>
    [Fact]
    public void FittingRowsHalveUntilTheArenaFits()
    {
        const long gib = 1L << 30;
        Assert.Equal(4096, ActivationArenaLimit.FittingRows(1152L << 20, gib, 8192));
        Assert.Equal(2048, ActivationArenaLimit.FittingRows(3 * gib, gib, 8192));
        Assert.Equal(1, ActivationArenaLimit.FittingRows(long.MaxValue / 2, gib, 8));
        string message = ActivationArenaLimit.Details(1152L << 20, gib, 8192, dependsOnRows: true);
        Assert.Contains("at 8192 rows per forward pass", message, StringComparison.Ordinal);
        Assert.Contains("at most 4096 rows per pass", message, StringComparison.Ordinal);
        Assert.DoesNotContain("rows", ActivationArenaLimit.Details(1152L << 20, gib, 8192, dependsOnRows: false), StringComparison.Ordinal);
    }

    /// <summary>The buffers of every compiled segment of the decoder (main and context pass); the arena is shared by name, the largest counts.</summary>
    private static List<CompiledBufferSize> Buffers(IBatchDecoder decoder)
    {
        var compiled = Assert.IsType<MultiSequenceDecoder>(decoder).Compiled;
        return [.. compiled.Segments.OfType<CompileOnlySegment>().SelectMany(s => s.Buffers)];
    }

    private static string Mib(long bytes) => bytes >= 1L << 30
        ? (bytes / (double)(1L << 30)).ToString("F2", CultureInfo.InvariantCulture) + " GiB"
        : (bytes / (double)(1L << 20)).ToString("F0", CultureInfo.InvariantCulture) + " MiB";
}
