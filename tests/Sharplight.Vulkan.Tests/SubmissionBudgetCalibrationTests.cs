using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Budgeted execution (<see cref="DeviceInfo.SubmissionBudgetMs"/>, 250 ms on integrated GPUs) measures the launches of each new run shape before it
/// plans the submissions. The measurement started with one launch per submission and grows from there (#2870): one submission per launch cost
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
    /// A graph of 200 products on a device with a 250 ms budget: each new row count is measured in a few submissions (not one per launch), and the
    /// results equal those of the unbudgeted device.
    /// </summary>
    [Fact]
    public void Budgeted_runs_measure_a_new_shape_in_few_submissions()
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
        foreach (int t in new[] { 3, 8, 3 })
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

        // One plan per row count; the repeated count replays its plan.
        Assert.Equal(2, plans.Length);
        foreach (string plan in plans)
        {
            TestContext.Current.SendDiagnosticMessage(plan);
            var match = System.Text.RegularExpressions.Regex.Match(plan, @": (\d+) launches measured in (\d+) submission");
            Assert.True(match.Success, plan);
            int launches = int.Parse(match.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
            int submissions = int.Parse(match.Groups[2].Value, System.Globalization.CultureInfo.InvariantCulture);
            Assert.True(launches >= Layers, plan);
            Assert.True(submissions <= 16, $"{submissions} submissions for {launches} launches: {plan}");
        }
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
