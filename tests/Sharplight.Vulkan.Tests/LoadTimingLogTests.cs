using Sharplight.Runtime;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The provider's load timing lines (lowering, kernels and pipelines, weight upload) go to the compilation's
/// <see cref="CompileOptions.TimingLog"/> when it has one (#1105), like Core's lines.
/// </summary>
public sealed class LoadTimingLogTests
{
    [Fact]
    public void Provider_load_lines_go_to_the_compilations_timing_log()
    {
        Gpu.RequireVulkan();
        var tg = new TG();
        var x = tg.InF("x", TG.T, 64);
        var w = tg.WF("w", Rnd.F(128 * 64, 3, 0.05f), 128, 64);
        tg.B.Output("y", tg.B.MatMul(x, w));
        var lines = new List<string>();
        using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = new CompileOptions
            {
                MaxTokens = 4,
                ContextLength = 4,
                TimingLog = line =>
                {
                    lock (lines)
                    {
                        lines.Add(line);
                    }
                },
            },
        });

        Assert.Contains(lines, l => l.StartsWith("[load] lower segment", StringComparison.Ordinal));
        Assert.Contains(lines, l => l.StartsWith("[load] kernels and pipelines segment", StringComparison.Ordinal));
        Assert.Contains(lines, l => l.StartsWith("[load] upload segment", StringComparison.Ordinal));
    }
}
