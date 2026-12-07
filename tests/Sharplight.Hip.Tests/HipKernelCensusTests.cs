namespace Sharplight.Hip.Tests;

/// <summary>
/// The kernel census (#2034, <see cref="HipKernelCensus"/>). The dump-directory run is opt-in: <c>SHARPLIGHT_HIP_CENSUS_DIR</c> names a
/// <c>SHARPLIGHT_DUMP_KERNELS</c> directory, <c>SHARPLIGHT_HIP_CENSUS_ARCH</c> the architectures (comma-separated, default gfx1100,gfx942),
/// <c>SHARPLIGHT_HIP_CENSUS_PER_ENTRY</c> caps the kernels per file and entry point (default all) and <c>SHARPLIGHT_HIP_CENSUS_REPORT</c>
/// is the Markdown report written (default: the test output), <c>SHARPLIGHT_HIP_CENSUS_TSV</c> a file of one line per kernel
/// (<see cref="HipKernelCensus.Lines"/>) and <c>SHARPLIGHT_HIP_CENSUS_SHARD=i/n</c> takes every n-th kernel from the i-th: hiprtc compiles
/// one kernel at a time per process, so <c>tools/hip/census.sh</c> runs the shards as parallel processes and merges their lines.
/// </summary>
public sealed class HipKernelCensusTests(ITestOutputHelper output)
{
    [Fact]
    public void ParsesADumpedKernel()
    {
        string dir = Directory.CreateTempSubdirectory("census").FullName;
        try
        {
            string path = Path.Combine(dir, "matmul_matvec_sk_0123456789ab.slang");
            File.WriteAllText(path, "// macros: K=4096 KERNEL_MATVEC_SK=1 SLOPES={1.0, 2.0}\n#include \"common.slang\"\n");

            var kernel = HipKernelCensus.Parse(path);

            Assert.NotNull(kernel);
            Assert.Equal("matmul.slang", kernel.File);
            Assert.Equal("matvec_sk", kernel.Entry);
            Assert.Equal("{1.0, 2.0}", kernel.Macros["SLOPES"]);
            Assert.Equal("4096", kernel.Macros["K"]);
            Assert.DoesNotContain("#include \"common.slang\"\n", kernel.Source[..30], StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void GroupsFailuresByTheirFirstError()
    {
        string a = HipKernelCensus.Cause("hiprtc rejected matmul_main.hip (6):\nmatmul_main.hip:120:7: error: use of undeclared identifier 'x12'");
        string b = HipKernelCensus.Cause("hiprtc rejected rows_main.hip (6):\nrows_main.hip:9:1: error: use of undeclared identifier 'x3'");

        Assert.Equal(a, b);
        Assert.StartsWith("hiprtc: ", a, StringComparison.Ordinal);
    }

    [Fact]
    public void CompilesTheKernelsOfADumpDirectory()
    {
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_HIP_CENSUS_DIR") is not { Length: > 0 }, "SHARPLIGHT_HIP_CENSUS_DIR not set (opt-in census over a kernel dump).");
        HipTestEnvironment.RequireHiprtc();
        string dir = Environment.GetEnvironmentVariable("SHARPLIGHT_HIP_CENSUS_DIR")!;
        int perEntry = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_HIP_CENSUS_PER_ENTRY"), out int n) ? n : 0;
        var architectures = (Environment.GetEnvironmentVariable("SHARPLIGHT_HIP_CENSUS_ARCH") is { Length: > 0 } list ? list : "gfx1100,gfx942").Split(',');
        var shard = (Environment.GetEnvironmentVariable("SHARPLIGHT_HIP_CENSUS_SHARD") ?? "0/1").Split('/');
        var kernels = HipKernelCensus.ReadDumps(dir, perEntry, int.Parse(shard[0], System.Globalization.CultureInfo.InvariantCulture), int.Parse(shard[1], System.Globalization.CultureInfo.InvariantCulture));
        var lines = new List<string>();
        Assert.NotEmpty(kernels);

        var report = new System.Text.StringBuilder();
        report.AppendLine($"{kernels.Count} Slang kernels of {dir} ({kernels.Select(k => k.File + ":" + k.Entry).Distinct().Count()} entry points), hiprtc {HiprtcTranslator.HiprtcVersion}");
        report.AppendLine();
        foreach (string architecture in architectures)
        {
            var started = System.Diagnostics.Stopwatch.StartNew();
            var result = HipKernelCensus.Run(kernels, architecture, TestContext.Current.CancellationToken);
            report.AppendLine(HipKernelCensus.Report(result));
            lines.AddRange(HipKernelCensus.Lines(result));
            report.AppendLine($"({started.Elapsed.TotalSeconds:F0} s)");
            report.AppendLine();
        }

        if (Environment.GetEnvironmentVariable("SHARPLIGHT_HIP_CENSUS_REPORT") is { Length: > 0 } reportPath)
        {
            File.WriteAllText(reportPath, report.ToString());
        }

        if (Environment.GetEnvironmentVariable("SHARPLIGHT_HIP_CENSUS_TSV") is { Length: > 0 } tsvPath)
        {
            File.WriteAllLines(tsvPath, lines);
        }

        output.WriteLine(report.ToString());
    }
}
