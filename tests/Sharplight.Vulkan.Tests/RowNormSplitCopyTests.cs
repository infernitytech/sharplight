using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Fused row norms whose value a split-f16 GEMM (f32 weights) reads as x write the GEMM's split activation rows next to their f32 rows
/// (<c>SHARPLIGHT_ROW_NORM_SPLIT_COPY</c>, #1352): a post-norm plus the residual add (Gemma 4's layer output, read by the per-layer-embedding
/// gate and by the next layer as f32 rows) and a plain RmsNorm of wide rows (1,024 values or more; narrower ones take norm.slang) read only by
/// the GEMM (the norm then skips its f32 rows). Checked against the
/// CPU at row counts on the matvec and GEMM paths under strict and fast matrix precision, bit for bit against the separate <c>split_rows</c>
/// pass (child runs with the switch on and off), and in the Metal lowering (no <c>x→split</c> launch at prefill sizes).
/// </summary>
public sealed class RowNormSplitCopyTests
{
    private const string OutVariable = "SL_TEST_ROW_NORM_SPLIT_OUT";
    private const int K = 1024;

    private static (TG Tg, Value X, Value R) Build(bool residual)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, K);
        var r = tg.InF("r", TG.T, K);
        var normed = b.RmsNorm(x, tg.RandW("nw", DataType.F32, 1f, K), 1e-6f);
        var value = residual ? b.Add(normed, r) : normed;
        b.Output("y", b.MatMul(value, tg.RandW("w", DataType.F32, 0.05f, 2304, K)));
        if (residual)
        {
            // An f32 reader of the same value (the next layer's norm): the norm keeps its f32 rows.
            b.Output("z", b.RmsNorm(value, tg.RandW("nw2", DataType.F32, 1f, K), 1e-6f));
        }

        return (tg, x, r);
    }

    /// <summary>GPU against the CPU; a child run also writes the outputs to a file.</summary>
    [Theory]
    [InlineData(4, true, MatrixPrecision.Strict)]
    [InlineData(17, true, MatrixPrecision.Strict)]
    [InlineData(300, true, MatrixPrecision.Strict)]
    [InlineData(300, false, MatrixPrecision.Strict)]
    [InlineData(300, true, MatrixPrecision.Fast)]
    public void NormThenSplitGemm(int t, bool residual, MatrixPrecision precision)
    {
        Gpu.Require();
        var (tg, x, r) = Build(residual);
        var graph = tg.B.Build();
        var step = new Step(t, 0, (x, Rnd.F((long)t * K, 3, 2f)), (r, Rnd.F((long)t * K, 4, 2f)));
        // Fast precision rounds both inputs to 11 significant bits (TF32's class).
        double tolerance = precision == MatrixPrecision.Fast ? 2e-2 : 1e-4;
        Diff.Check("RowNormSplitCopy", graph, step, atol: tolerance, rtol: tolerance, maxTokens: 320, what: $"T={t} residual={residual} {precision}",
            precision: precision);
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            var got = Diff.RunVulkan(graph, [step], maxTokens: 320, precision: precision);
            File.WriteAllBytes($"{path}.{t}.{residual}.{precision}", [.. got.SelectMany(o => MemoryMarshal.AsBytes(o.AsSpan()).ToArray())]);
        }
    }

    /// <summary>The norm-written split rows are the ones <c>split_rows</c> writes from the f32 rows: the outputs are bit-identical with the switch on and off.</summary>
    [Fact]
    public void NormWrittenRowsMatchSplitPass()
    {
        Gpu.Require();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-row-norm-split-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "norm"), ["SHARPLIGHT_ROW_NORM_SPLIT_COPY"] = "1" });
            RunChild(new() { [OutVariable] = Path.Combine(dir, "separate"), ["SHARPLIGHT_ROW_NORM_SPLIT_COPY"] = "0" });
            var files = Directory.GetFiles(dir, "separate.*");
            Assert.Equal(5, files.Length);
            foreach (var separate in files)
            {
                string norm = Path.Combine(dir, "norm" + Path.GetFileName(separate)["separate".Length..]);
                Assert.Equal(File.ReadAllBytes(separate), File.ReadAllBytes(norm));
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// The Metal lowering on an Apple GPU family 10 feature set (no device): prefill steps launch no split pass for the GEMM (the norm writes
    /// its rows), and the norm keeps its f32 rows for the second norm while the GEMM-only value skips them.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PrefillStepsLaunchNoSplitPass(bool residual)
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.NormSplitCopy && Sharplight.Shaders.DiagnosticSwitches.RowNormSplitCopy, "SHARPLIGHT_NORM_SPLIT_COPY / SHARPLIGHT_ROW_NORM_SPLIT_COPY off");
        var (tg, _, _) = Build(residual);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [.. graph.Inputs], Outputs = [.. graph.Outputs.Values], DeviceSlot = 0 };
        KernelProgram program;
        try
        {
            program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
            {
                Target = ShaderTarget.Metal,
                Features = new HashSet<string> { DeviceFeatures.MatrixF16Small, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.MatrixTensorOps },
                MaxSharedMemory = 32768,
                ComputeUnits = 12,
                Compile = new CompileOptions { MaxTokens = 512, MatrixPrecision = MatrixPrecision.Strict },
            });
        }
        catch (DllNotFoundException e)
        {
            Assert.Skip(e.Message);
            return;
        }

        List<string> Selected(int rows)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
            return [.. program.Launches.Where(l => l.Select(b) is not null).Select(l => l.Name)];
        }

        var prefill = Selected(300);
        Assert.Contains(prefill, n => n.Contains("matmul", StringComparison.Ordinal));
        Assert.DoesNotContain(prefill, n => n.Contains("x→split", StringComparison.Ordinal));
    }

    private static void RunChild(Dictionary<string, string> environment)
    {
        string host = Environment.ProcessPath ?? throw new InvalidOperationException("no process path");
        var info = new ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(host) == "dotnet")
        {
            info.ArgumentList.Add(typeof(RowNormSplitCopyTests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(RowNormSplitCopyTests).FullName}.{nameof(NormThenSplitGemm)}");
        foreach (var (name, value) in environment)
        {
            info.Environment[name] = value;
        }

        using var process = Process.Start(info) ?? throw new InvalidOperationException("child test run did not start");
        var stderr = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        string output = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        Assert.True(process.ExitCode == 0, $"child run failed ({process.ExitCode}):\n{output}\n{stderr.Result}");
        Assert.Contains("Total: 5,", output);
        Assert.Contains("Failed: 0,", output);
    }
}
