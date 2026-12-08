using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>Differential harness: runs one graph on the Vulkan device and on the CPU oracle and compares outputs.</summary>
internal static class Diff
{
    public static readonly ConcurrentDictionary<string, (double MaxAbs, double MaxScaled, int Cases)> Results = new();

    /// <summary>Largest relative RMS error (sqrt(sum d^2 / sum ref^2) of one output in one step) per op and case.</summary>
    public static readonly ConcurrentDictionary<string, double> RelativeRms = new();

    /// <summary>Features the CPU oracle runs without, so that it computes in f32 (the integer-dot matmuls quantize activations).</summary>
    private static readonly HashSet<string> s_exactOracle = [DeviceFeatures.IntDot];

    static Diff()
    {
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
        {
            try
            {
                var lines = Results.OrderBy(kv => kv.Key).Select(kv => $"{kv.Key,-40} cases={kv.Value.Cases,3} maxAbs={kv.Value.MaxAbs:E2} maxErr/tol={kv.Value.MaxScaled:F3}")
                    .Concat(RelativeRms.OrderBy(kv => kv.Key).Select(kv => $"{kv.Key,-60} relRms={kv.Value:E2}"));
                File.WriteAllLines(Path.Combine(AppContext.BaseDirectory, "diff-summary.txt"), lines);
            }
            catch { }
        };
    }

    private static CompiledModel Compile(IComputeDevice dev, ComputeGraph g, long maxTokens, long ctx, IReadOnlySet<string>? disabledFeatures = null,
        bool allowReducedPrecision = false, bool cpuFallback = false, long rowInvariantRows = 0, MatrixPrecision precision = MatrixPrecision.Strict,
        MatMulKernelOptions? matMulKernels = null, bool batchInvariant = false)
        => CompiledModel.Compile(g, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = dev }],
            Fallback = cpuFallback ? new DeviceSlot { Device = Gpu.Cpu } : null,
            Compile = new CompileOptions
            {
                MaxTokens = maxTokens,
                ContextLength = ctx,
                SymbolBounds = new Dictionary<string, long> { ["R"] = maxTokens, [Models.WellKnown.RunSymbol] = maxTokens },
                DisabledFeatures = WithSmallMatrices(disabledFeatures),
                MatrixPrecision = allowReducedPrecision ? MatrixPrecision.Reduced : precision,
                RowInvariantRows = rowInvariantRows,
                MatMulKernels = matMulKernels,
                BatchInvariant = batchInvariant,
            },
            DeviceReserveBytes = 0,
        });

    /// <summary>
    /// A test that turns the f16 matrix units off (to reach the SIMT or exact paths) turns off their 8x8 form too
    /// (<see cref="DeviceFeatures.MatrixF16Small"/>, Metal), which would otherwise take the same matmuls with f16 operands; and the
    /// block-scaled FP8 mode is off (see below).
    /// </summary>
    private static IReadOnlySet<string> WithSmallMatrices(IReadOnlySet<string>? disabledFeatures)
    {
        var features = new HashSet<string>(disabledFeatures ?? new HashSet<string>());
        if (features.Contains(DeviceFeatures.MatrixF16))
        {
            features.Add(DeviceFeatures.MatrixF16Small);
        }

        // The CPU references model the checkpoints' f32 FP8 scales: the block-scaled FP8 mode (the default where the device has it)
        // requantizes the weights to power-of-two scales, so these comparisons keep it off unless a test process asks for it
        // (Fp8BlockScaledTests runs its GPU checks with SHARPLIGHT_FP8_BLOCK_SCALED=1 against a reference of that rounding).
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_FP8_BLOCK_SCALED") != "1")
        {
            features.Add(DeviceFeatures.BlockScaledFp8);
        }

        return features;
    }

        private static RunParameters Params(Step s)
    {
        var p = new RunParameters();
        p.Symbols["T"] = s.T; p.Symbols["R"] = s.R ?? s.T;
        p.Scalars["n_past"] = s.Past;
        foreach (var (name, value) in s.Symbols ?? new Dictionary<string, long>())
        {
            p.Symbols[name] = value;
        }

        return p;
    }

    private static void Feed(CompiledModel m, Step s)
    {
        foreach (var (v, data) in s.Inputs)
        {
            switch (data)
            {
                case float[] f: m.SetInput(v, MemoryMarshal.AsBytes(f.AsSpan())); break;
                case int[] i: m.SetInput(v, MemoryMarshal.AsBytes(i.AsSpan())); break;
                case long[] l: m.SetInput(v, MemoryMarshal.AsBytes(l.AsSpan())); break;
                case Half[] h: m.SetInput(v, MemoryMarshal.AsBytes(h.AsSpan())); break;
                default: throw new ArgumentException("input data must be float[], Half[], int[] or long[]");
            }
        }
    }

    /// <summary>
    /// Runs all steps on the Vulkan device only (state persists across steps); per step, every f32 output concatenated.
    /// <paramref name="rowInvariantRows"/> sets <see cref="CompileOptions.RowInvariantRows"/>, <paramref name="allowReducedPrecision"/>
    /// <see cref="CompileOptions.MatrixPrecision"/> <see cref="MatrixPrecision.Reduced"/> (else <paramref name="precision"/>); <paramref name="inspect"/>
    /// sees the compiled model before the first step; <paramref name="batchInvariant"/> sets <see cref="CompileOptions.BatchInvariant"/>.
    /// </summary>
    public static List<float[]> RunVulkan(ComputeGraph g, IReadOnlyList<Step> steps, long maxTokens = 64, long ctx = 64, IReadOnlySet<string>? disabledFeatures = null,
        long rowInvariantRows = 0, bool allowReducedPrecision = false, MatrixPrecision precision = MatrixPrecision.Strict, Action<CompiledModel>? inspect = null,
        bool batchInvariant = false)
    {
        Gpu.Require();
        using var vk = Compile(Gpu.Device!, g, maxTokens, ctx, disabledFeatures, allowReducedPrecision, rowInvariantRows: rowInvariantRows, precision: precision,
            batchInvariant: batchInvariant);
        inspect?.Invoke(vk);
        var results = new List<float[]>();
        foreach (var s in steps)
        {
            var p = Params(s);
            Feed(vk, s);
            vk.Run(p);
            var outputs = new List<float>();
            foreach (var (name, v) in g.Outputs.Where(o => o.Value.Type == DataType.F32))
            {
                var x = new float[v.Shape.Elements(p.Symbols)];
                vk.GetOutput<float>(name, x);
                outputs.AddRange(x);
            }

            results.Add([.. outputs]);
        }

        return results;
    }

    /// <summary>
    /// Runs all steps on the CPU oracle only (exact: no int8-quantized activations; state persists across steps); per step, every f32
    /// output concatenated.
    /// </summary>
    public static List<float[]> RunCpu(ComputeGraph g, IReadOnlyList<Step> steps, long maxTokens = 64, long ctx = 64)
    {
        using var cpu = Compile(Gpu.Cpu, g, maxTokens, ctx, s_exactOracle);
        var results = new List<float[]>();
        foreach (var s in steps)
        {
            var p = Params(s);
            Feed(cpu, s);
            cpu.Run(p);
            var outputs = new List<float>();
            foreach (var (name, v) in g.Outputs.Where(o => o.Value.Type == DataType.F32))
            {
                var x = new float[v.Shape.Elements(p.Symbols)];
                cpu.GetOutput<float>(name, x);
                outputs.AddRange(x);
            }

            results.Add([.. outputs]);
        }

        return results;
    }

    /// <summary>
    /// Runs all steps on both devices (state persists across steps) and compares every graph output.
    /// Returns the largest |a-b| seen. <paramref name="disabledFeatures"/> are turned off for the Vulkan compilation
    /// (to exercise the portable fallback kernels on a device that has the features); <paramref name="allowReducedPrecision"/>
    /// lets the Vulkan compilation use reduced-precision products. <paramref name="cpuFallback"/> places the nodes Vulkan does not support on the CPU
    /// (a mixed compilation), and <paramref name="inspect"/> sees the Vulkan-side model before the first step. <paramref name="precision"/>
    /// is the Vulkan compilation's matrix precision, <paramref name="matMulKernels"/> its matmul kernel overrides. <paramref name="rmsTol"/>
    /// adds that fraction of each float output's root mean square (in the oracle) to its tolerance: for products whose rounding error scales
    /// with the output's magnitude, not with the entry's own value (entries that cancel to near zero; #1230). <paramref name="stepAtol"/>
    /// gives a step (by index) an absolute tolerance of its own in place of <paramref name="atol"/> (null or a value &lt;= 0: <paramref name="atol"/>),
    /// for a row count that takes a kernel form with a coarser bound than the other steps'.
    /// </summary>
    public static double Check(string op, ComputeGraph g, IReadOnlyList<Step> steps, double atol = 1e-4, double rtol = 1e-4, long maxTokens = 64, long ctx = 64, string? what = null,
        IReadOnlySet<string>? disabledFeatures = null, bool allowReducedPrecision = false, bool cpuFallback = false, Action<CompiledModel>? inspect = null,
        MatrixPrecision precision = MatrixPrecision.Strict, MatMulKernelOptions? matMulKernels = null, IComputeDevice? device = null, double rmsTol = 0,
        Func<int, double>? stepAtol = null)
    {
        if (device is null)
        {
            Gpu.Require();
        }

        using var vk = Compile(device ?? Gpu.Device!, g, maxTokens, ctx, disabledFeatures, allowReducedPrecision, cpuFallback, precision: precision, matMulKernels: matMulKernels);
        inspect?.Invoke(vk);
        CompiledModel cpu;
        try
        {
            // The oracle stays exact: no int8-quantized activations on the CPU's integer-dot kernels.
            cpu = Compile(Gpu.Cpu, g, maxTokens, ctx, s_exactOracle);
        }
        catch (NotSupportedException e)
        {
            Assert.Skip("CPU oracle does not support this graph yet: " + e.Message);
            return 0;
        }
        using var _ = cpu;
        double maxAbs = 0, maxScaled = 0;
        for (int si = 0; si < steps.Count; si++)
        {
            var s = steps[si];
            var p = Params(s);
            var vkParameters = Params(s);
            Feed(vk, s); Feed(cpu, s);
            vk.Run(vkParameters); cpu.Run(p);
            // Data-dependent ops (NonMaxSuppression, ...) publish their counts: both devices must find the same.
            foreach (var (symbol, value) in p.Symbols)
            {
                long found = vkParameters.Symbols.GetValueOrDefault(symbol, -1);
                Assert.True(found == value, $"{op} {what} step {si}: symbol {symbol} is {found} on vulkan, {value} on cpu");
            }
            foreach (var (name, v) in g.Outputs)
            {
                long n = v.Shape.Elements(p.Symbols);
                if (v.Type == DataType.I32)
                {
                    var a = new int[n];
                    var b = new int[n];
                    vk.GetOutput<int>(name, a); cpu.GetOutput<int>(name, b);
                    for (long i = 0; i < n; i++)
                    {
                        if (a[i] != b[i])
                        {
                            Assert.Fail($"{op} {what} step {si} output {name}[{i}]: vulkan {a[i]} != cpu {b[i]}" + IntRows(g, vk, cpu, name, v, i, a, b, p.Symbols));
                        }
                    }

                    continue;
                }
                if (v.Type == DataType.I64)
                {
                    var a = new long[n];
                    var b = new long[n];
                    vk.GetOutput<long>(name, a); cpu.GetOutput<long>(name, b);
                    for (long i = 0; i < n; i++)
                    {
                        if (a[i] != b[i])
                        {
                            Assert.Fail($"{op} {what} step {si} output {name}[{i}]: vulkan {a[i]} != cpu {b[i]}");
                        }
                    }

                    continue;
                }
                var x = new float[n];
                var y = new float[n];
                vk.GetOutput<float>(name, x); cpu.GetOutput<float>(name, y);
                double outputAtol = stepAtol?.Invoke(si) is > 0 and var own ? own : atol;
                if (rmsTol > 0 && n > 0)
                {
                    double squares = 0;
                    for (long i = 0; i < n; i++)
                    {
                        squares += double.IsFinite(y[i]) ? (double)y[i] * y[i] : 0;
                    }

                    outputAtol += rmsTol * Math.Sqrt(squares / n);
                }

                double sumDiff = 0, sumRef = 0;
                for (long i = 0; i < n; i++)
                {
                    sumDiff += ((double)x[i] - y[i]) * ((double)x[i] - y[i]);
                    sumRef += (double)y[i] * y[i];
                    double d = Math.Abs((double)x[i] - y[i]);
                    double tol = outputAtol + rtol * Math.Abs(y[i]);
                    if (double.IsNaN(x[i]) != double.IsNaN(y[i]) || (!double.IsNaN(y[i]) && d > tol))
                    {
                        Assert.Fail($"{op} {what} step {si} output {name}[{i}]: vulkan {x[i]:G9} vs cpu {y[i]:G9} (|d|={d:E2}, tol={tol:E2})");
                    }

                    if (!double.IsNaN(d))
                    {
                        maxAbs = Math.Max(maxAbs, d);
                        maxScaled = Math.Max(maxScaled, d / tol);
                    }
                }

                double rel = sumRef > 0 ? Math.Sqrt(sumDiff / sumRef) : Math.Sqrt(sumDiff);
                RelativeRms.AddOrUpdate($"{op} {what}", rel, (_, old) => Math.Max(old, rel));
            }
        }
        Results.AddOrUpdate(op, (maxAbs, maxScaled, 1), (_, o) => (Math.Max(o.MaxAbs, maxAbs), Math.Max(o.MaxScaled, maxScaled), o.Cases + 1));
        return maxAbs;
    }

    /// <summary>
    /// The context of an int32 mismatch (#591; the first mismatch alone does not tell a stale input from an unwritten row): how many entries and
    /// rows (last axis) differ, the whole failing row on both devices, and the same row of every other int32 output with as many rows (e.g. the
    /// candidates a selection chose among). Starts with " | rows" so that tools/xunit-annotations.py keeps it in the annotation.
    /// </summary>
    private static string IntRows(ComputeGraph g, CompiledModel vk, CompiledModel cpu, string name, Value v, long first, int[] a, int[] b,
        IReadOnlyDictionary<string, long> symbols)
    {
        long width = v.Shape.Rank > 1 ? v.Shape.Resolve(symbols)[^1] : a.Length;
        if (width <= 0)
        {
            return "";
        }

        long row = first / width, rows = a.Length / width;
        long entries = 0;
        var badRows = new SortedSet<long>();
        for (long i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i])
            {
                entries++;
                badRows.Add(i / width);
            }
        }

        static string Row(int[] x, long r, long w) => "[" + string.Join(",", x.AsSpan((int)(r * w), (int)w).ToArray()) + "]";
        var text = new System.Text.StringBuilder();
        text.Append($" | rows: {entries} of {a.Length} entries differ in {badRows.Count} of {rows} rows ({string.Join(",", badRows.Take(8))}");
        text.Append(badRows.Count > 8 ? ",...)" : ")");
        text.Append($"; {name} row {row}: vulkan {Row(a, row, width)} cpu {Row(b, row, width)}");
        foreach (var (other, o) in g.Outputs)
        {
            if (other == name || o.Type != DataType.I32 || o.Shape.Rank < 2)
            {
                continue;
            }

            long n = o.Shape.Elements(symbols), w = o.Shape.Resolve(symbols)[^1];
            if (w <= 0 || n / w != rows)
            {
                continue;
            }

            var x = new int[n];
            var y = new int[n];
            vk.GetOutput<int>(other, x); cpu.GetOutput<int>(other, y);
            text.Append($"; {other} row {row}: vulkan {Row(x, row, w)}" + (x.AsSpan().SequenceEqual(y) ? " (= cpu)" : $" cpu {Row(y, row, w)}"));
        }

        return text.ToString();
    }

    public static double Check(string op, ComputeGraph g, Step step, double atol = 1e-4, double rtol = 1e-4, long maxTokens = 64, long ctx = 64, string? what = null,
        IReadOnlySet<string>? disabledFeatures = null, bool allowReducedPrecision = false, MatrixPrecision precision = MatrixPrecision.Strict,
        MatMulKernelOptions? matMulKernels = null, double rmsTol = 0)
        => Check(op, g, [step], atol, rtol, maxTokens, ctx, what, disabledFeatures, allowReducedPrecision, precision: precision, matMulKernels: matMulKernels,
            rmsTol: rmsTol);
}
