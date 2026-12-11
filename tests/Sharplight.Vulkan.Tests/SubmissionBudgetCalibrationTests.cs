using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Budgeted execution (<see cref="DeviceInfo.SubmissionBudgetMs"/>, 250 ms on integrated GPUs) splits a run into submissions of about the budget,
/// planned from launch times: measured for a segment's first run shape, estimated from the nearest measured shape for later ones (#2900). The measurement started with one launch per submission and grows from there (#2870): one submission per launch cost
/// Nemotron ASR's 2,679-launch streaming encoder ~1.6 s per run shape on an RTX PRO 6000 and put live transcription on a DGX Spark 15-24 s behind.
/// </summary>
public sealed class SubmissionBudgetCalibrationTests
{
    private const int Width = 64;
    private const int Layers = 200;

    /// <summary>The calibration chunk doubles below 1/8 of the budget, halves above 1/2 of it and stays in between.</summary>
    [Fact]
    public void Calibration_chunks_grow_while_well_within_the_budget()
    {
        Assert.Equal(2, VulkanSegment.NextChunk(1, 0.01, 250));
        Assert.Equal(512, VulkanSegment.NextChunk(256, 31, 250));
        Assert.Equal(256, VulkanSegment.NextChunk(256, 32, 250));
        Assert.Equal(256, VulkanSegment.NextChunk(256, 125, 250));
        Assert.Equal(128, VulkanSegment.NextChunk(256, 126, 250));
        Assert.Equal(1, VulkanSegment.NextChunk(1, 1000, 250));
    }

    /// <summary>
    /// A graph of 200 products on a device with a 250 ms budget: the first row count is measured in a few submissions (not one per launch, #2870), a
    /// row count within 4x of a measured one is planned from it without a measurement and refined from its run (#2900), a larger step is measured
    /// again, and every result equals the unbudgeted device's bit for bit.
    /// </summary>
    [Fact]
    public void Budgeted_runs_plan_new_shapes_from_measured_ones()
    {
        Gpu.RequireVulkan();
        var tg = new TG();
        var x = tg.InF("x", TG.T, Width);
        var h = x;
        for (int i = 0; i < Layers; i++)
        {
            // Scaled so the values stay near 1 over all products.
            h = tg.B.MatMul(h, tg.WF($"w{i}", Rnd.F(Width * Width, 10 + i, 1.7f / MathF.Sqrt(Width)), Width, Width));
        }

        tg.B.Output("y", h);
        var graph = tg.B.Build();
        var lines = new List<string>();
        using var budgeted = Gpu.Open(new DeviceOptions { SubmissionBudget = TimeSpan.FromMilliseconds(250) });
        using var onBudget = Compile(graph, budgeted, lines);
        using var plain = Compile(graph, Gpu.Device!, null);
        // 1: measured; 8: 8x of 1, measured; 3: planned from 8; 5: planned from 8; 3 and 1 again: replayed.
        foreach (int t in new[] { 1, 8, 3, 5, 3, 1 })
        {
            var xs = Rnd.F((long)t * Width, t);
            var expected = Run(plain, x, xs, t);
            var got = Run(onBudget, x, xs, t);
            Assert.Equal(expected, got);
        }

        string[] plans;
        lock (lines)
        {
            plans = [.. lines.Where(l => l.StartsWith("[load] budget plan", StringComparison.Ordinal))];
        }

        foreach (string plan in plans)
        {
            TestContext.Current.SendDiagnosticMessage(plan);
        }

        var measured = plans.Where(p => p.Contains(" launches measured in ", StringComparison.Ordinal)).ToList();
        Assert.Equal(2, measured.Count);
        Assert.Equal(2, plans.Count(p => p.Contains(" launches estimated from T=8", StringComparison.Ordinal)));
        Assert.Equal(2, plans.Count(p => p.Contains(" refined from its run ", StringComparison.Ordinal)));
        Assert.Equal(6, plans.Length);
        foreach (string plan in measured)
        {
            var match = System.Text.RegularExpressions.Regex.Match(plan, @": (\d+) launches measured in (\d+) submission");
            Assert.True(match.Success, plan);
            int launches = int.Parse(match.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
            int submissions = int.Parse(match.Groups[2].Value, System.Globalization.CultureInfo.InvariantCulture);
            Assert.True(launches >= Layers, plan);
            Assert.True(submissions <= 16, $"{submissions} submissions for {launches} launches: {plan}");
        }
    }

    /// <summary>
    /// The reference of a new shape: the measured shape it grows least from (a shrinking symbol counts 1), then the nearest; none when a symbol grows
    /// more than 4x or from 0.
    /// </summary>
    [Fact]
    public void A_new_shape_is_estimated_from_the_measured_shape_it_grows_least_from()
    {
        long[][] measured = [[10, 1], [40, 1], [12, 0]];
        Assert.Equal(1, VulkanSegment.ChooseReference([30, 1], measured, out double scale));
        Assert.Equal(1, scale);
        Assert.Equal(1, VulkanSegment.ChooseReference([41, 1], measured, out scale));
        Assert.Equal(41.0 / 40, scale);
        // A shape that only shrinks needs no scaling, so it wins over a nearer one that grows.
        Assert.Equal(1, VulkanSegment.ChooseReference([11, 1], measured, out _));
        Assert.Equal(0, VulkanSegment.ChooseReference([11, 1], measured[..1], out scale));
        Assert.Equal(1.1, scale, 9);
        Assert.Equal(-1, VulkanSegment.ChooseReference([200, 1], measured, out _));
        Assert.Equal(-1, VulkanSegment.ChooseReference([200, 2], measured, out _));
        Assert.Equal(2, VulkanSegment.ChooseReference([12, 0], measured, out scale));
        Assert.Equal(1, scale);
    }

    /// <summary>Estimates scale the measured times; a launch measured at 0 (not run there) takes its largest neighbour or the mean.</summary>
    [Fact]
    public void Estimates_scale_measured_times_and_stand_in_for_launches_not_run()
    {
        double[] est = VulkanSegment.EstimateFrom([1, 0, 9, 1, 1, 1, 1, 1, 0, 1], 2);
        Assert.Equal([2, 18, 18, 2, 2, 2, 2, 2, 4, 2], est);
    }

    /// <summary>A run's chunk times rescale their launches; chunking keeps each chunk within the budget and a launch above it alone.</summary>
    [Fact]
    public void Refined_estimates_rechunk_within_the_budget()
    {
        double[] est = [10, 10, 10, 10];
        VulkanSegment.Refine(est, [(0, 2, 20), (2, 4, 20)], [2, 300]);
        Assert.Equal([1, 1, 150, 150], est);
        Assert.Equal([(0, 3, 152.0), (3, 4, 150.0)], VulkanSegment.Chunking(est, 250, 1000));
        Assert.Equal([(0, 1, 400.0), (1, 2, 1.0)], VulkanSegment.Chunking([400, 1], 250, 1000));
        Assert.Equal([(0, 2, 2.0), (2, 3, 1.0)], VulkanSegment.Chunking([1, 1, 1], 250, 2));
    }

    private static CompiledModel Compile(ComputeGraph graph, IComputeDevice device, List<string>? lines) => CompiledModel.Compile(graph, new PlacementOptions
    {
        Devices = [new DeviceSlot { Device = device }],
        Compile = new CompileOptions
        {
            MaxTokens = 8,
            ContextLength = 8,
            TimingLog = lines is null ? null : line =>
            {
                lock (lines)
                {
                    lines.Add(line);
                }
            },
        },
        DeviceReserveBytes = 0,
    });

    private static float[] Run(CompiledModel model, Value x, float[] xs, int t)
    {
        model.SetInput(x, MemoryMarshal.AsBytes(xs.AsSpan()));
        var p = new RunParameters();
        p.Symbols["T"] = t;
        model.Run(p);
        var y = new float[t * Width];
        model.GetOutput<float>("y", y);
        return y;
    }
}
