using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Bench;
using Sharplight.Cpu;
using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Import.Onnx;
using Sharplight.Metal;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan;

namespace OnnxBench;

/// <summary>One model on one provider: import, compile, parity against the reference, timing, optional profile.</summary>
internal sealed class ModelBench(BenchArguments arguments, ReferenceManifest manifest, Dictionary<string, object?> result)
{
    public int Run()
    {
        result["stage"] = "start";
        try
        {
            return RunCore();
        }
        catch (Exception e)
        {
            result["error"] = Truncate(e.GetType().Name + ": " + e.Message, 1500);
            return 1;
        }
    }

    private int RunCore()
    {
        int batch = arguments.Batch ?? manifest.Batches[0];
        result["model"] = manifest.Name;
        result["batch"] = batch;
        result["reducedPrecision"] = arguments.ReducedPrecision;
        result["splitHalf"] = arguments.SplitHalf;
        result["fastPrecision"] = arguments.FastPrecision;

        IExecutionProvider provider = arguments.Provider switch
        {
            "cpu" => new CpuProvider(new CpuProviderOptions(), new OnnxImageDecoder()),
            CudaProvider.ProviderName => new CudaProvider(),
            MetalProvider.ProviderName => new MetalProvider(),
            _ => new VulkanProvider(),
        };
        var availability = provider.CheckAvailability();
        if (!availability.IsAvailable)
        {
            result["stage"] = "provider";
            result["error"] = availability.Reason;
            return 2;
        }

        var deviceInfo = BenchDevices.Select(provider, arguments.Device);
        using var device = provider.OpenDevice(deviceInfo);
        result["device"] = deviceInfo.ToString();
        // Ops without a GPU kernel (data-dependent ones) run on the CPU, as in the ONNX tests.
        var cpu = new CpuProvider(new CpuProviderOptions(), new OnnxImageDecoder());
        using var fallback = arguments.Provider == "cpu" ? null : cpu.OpenDevice(cpu.GetDevices()[0]);

        var (definition, graph, compiled) = Compile(device, fallback, batch);
        using var compiledModel = compiled;
        var run = new RunParameters();
        run.Symbols[OnnxGraphAdapter.BatchSymbol] = batch;

        result["stage"] = "run";
        SetInputs(compiledModel, graph, run, batch);
        var first = Stopwatch.StartNew();
        compiledModel.Run(run);
        result["firstRunMs"] = Math.Round(first.Elapsed.TotalMilliseconds, 3);
        CheckParity(compiledModel, graph, run, batch);
        Time(compiledModel, graph, run);
        if (arguments.Profile)
        {
            Profile(compiledModel, run);
        }

        result["stage"] = "ok";
        foreach (var resource in definition.OwnedResources)
        {
            resource.Dispose();
        }

        return 0;
    }

    /// <summary>Imports with a symbolic batch first and falls back to a fixed batch for graphs that reshape across it.</summary>
    private (ModelDefinition, ComputeGraph, CompiledModel) Compile(IComputeDevice device, IComputeDevice? fallback, int batch)
    {
        bool[] attempts = manifest.FixBatch ? [true] : [false, true];
        Exception? last = null;
        foreach (bool fixBatch in attempts)
        {
            CompiledModel? compiled = null;
            try
            {
                var options = new OnnxImportOptions { AllowHalfBlockScales = arguments.ReducedPrecision };
                foreach (var (name, values) in manifest.Constants)
                {
                    options.ConstantInputs[name] = values;
                }

                foreach (var (name, shape) in manifest.Inputs)
                {
                    options.InputShapes[name] = fixBatch ? shape.Select(d => d < 0 ? batch : d).ToArray() : shape;
                }

                result["stage"] = "import";
                var watch = Stopwatch.StartNew();
                var source = OnnxImporter.Open(manifest.ModelPath, options);
                var definition = OnnxGraphAdapter.Build(source, disabledGraphPasses: arguments.NoProjectionFusion ? [Sharplight.Graph.Optimization.GraphPasses.ProjectionMerge] : null);
                var graph = definition.Graph(OnnxGraphAdapter.MainGraph);
                result["importMs"] = Math.Round(watch.Elapsed.TotalMilliseconds);
                result["nodes"] = graph.Nodes.Count;

                result["stage"] = "compile";
                watch.Restart();
                compiled = CompiledModel.Compile(graph, new PlacementOptions
                {
                    Devices = [new DeviceSlot { Device = device }],
                    Fallback = fallback is null ? null : new DeviceSlot { Device = fallback },
                    Compile = new CompileOptions
                    {
                        SymbolBounds = new Dictionary<string, long> { [OnnxGraphAdapter.BatchSymbol] = batch },
                        SplitHalfMatMul = arguments.SplitHalf,
                        MatrixPrecision = arguments.ReducedPrecision ? MatrixPrecision.Reduced : arguments.FastPrecision ? MatrixPrecision.Fast : MatrixPrecision.Strict,
                    },
                    DeviceReserveBytes = 256L << 20,
                });
                result["compileMs"] = Math.Round(watch.Elapsed.TotalMilliseconds);
                result["segments"] = compiled.Plan.Segments.Count;
                result["fallbackSegments"] = compiled.Plan.Segments.Count(s => s.DeviceSlot != 0);
                result["fallbackOps"] = FallbackOps(compiled.Plan, device);
                result["segmentEnds"] = compiled.Plan.Segments.Take(compiled.Plan.Segments.Count - 1).GroupBy(s => s.Nodes[^1].Op.Name)
                    .ToDictionary(g => g.Key, g => g.Count());
                result["fixedBatch"] = fixBatch;
                return (definition, graph, compiled);
            }
            catch (Exception e) when (!fixBatch)
            {
                compiled?.Dispose();
                last = e;
                result["symbolicError"] = Truncate(e.Message);
            }
        }

        throw last ?? new InvalidOperationException("no compile attempt");
    }

    /// <summary>Feeds the reference inputs. The manifest lists pinned constants too, and the files are indexed by manifest position.</summary>
    private void SetInputs(CompiledModel compiled, ComputeGraph graph, RunParameters run, int batch)
    {
        var runtimeInputs = Enumerable.Range(0, manifest.Inputs.Length).Where(k => !manifest.Constants.ContainsKey(manifest.Inputs[k].Name)).ToArray();
        for (int gi = 0; gi < graph.Inputs.Count; gi++)
        {
            var value = graph.Inputs[gi];
            int k = Array.FindIndex(manifest.Inputs, x => x.Name == value.Name);
            if (k < 0)
            {
                k = runtimeInputs[gi];
            }

            var data = manifest.ReadData("in", k, batch) ?? throw new FileNotFoundException($"no reference input {k} for '{value.Name}'");
            var bytes = TensorCodec.Encode(data, value.Type);
            long want = value.Type.ByteSize(value.Shape.Elements(run.Symbols));
            if (bytes.Length != want)
            {
                throw new InvalidOperationException($"input '{value.Name}' {value.Type} {value.Shape}: have {bytes.Length} bytes, graph wants {want}");
            }

            compiled.SetInput(value, bytes);
            if (value.Type == DataType.F32)
            {
                floatInputs.Add((value, bytes));
            }
        }
    }

    /// <summary>The f32 inputs as fed by <see cref="SetInputs"/> (for <see cref="BenchArguments.VaryInput"/>).</summary>
    private readonly List<(Value Value, byte[] Bytes)> floatInputs = [];

    /// <summary>Feeds the f32 reference inputs scaled per element by a random factor in [0.8, 1.2] drawn with <paramref name="seed"/>.</summary>
    private void SetVariedInputs(CompiledModel compiled, int seed)
    {
        var random = new Random(seed);
        foreach (var (value, bytes) in floatInputs)
        {
            var values = MemoryMarshal.Cast<byte, float>(bytes).ToArray();
            for (int i = 0; i < values.Length; i++)
            {
                values[i] *= 0.8f + 0.4f * random.NextSingle();
            }

            compiled.SetInput<float>(value, values);
        }
    }

    private void CheckParity(CompiledModel compiled, ComputeGraph graph, RunParameters run, int batch)
    {
        var outputs = graph.Outputs.Select(o => (o.Key, Data: TensorCodec.ReadOutput(compiled, o.Key, o.Value, run))).ToList();
        if (Environment.GetEnvironmentVariable("ONNXBENCH_DUMP_OUTPUTS") is { Length: > 0 } dumpDir)
        {
            // Raw f32 outputs of the parity run, one file per output in graph order, for bitwise A/B between builds (#476).
            Directory.CreateDirectory(dumpDir);
            for (int i = 0; i < outputs.Count; i++)
            {
                File.WriteAllBytes(Path.Combine(dumpDir, $"out{i}.f32"), System.Runtime.InteropServices.MemoryMarshal.AsBytes(outputs[i].Data.AsSpan()).ToArray());
            }
        }

        var comparisons = new List<object>();
        bool allOk = true;
        double worstRms = 0;
        for (int k = 0; k < manifest.Outputs.Length; k++)
        {
            int gi = outputs.FindIndex(o => o.Key == manifest.Outputs[k]);
            gi = gi < 0 ? k : gi;
            var expected = manifest.ReadData("out", k, batch);
            if (gi >= outputs.Count || expected is null)
            {
                comparisons.Add(new { name = manifest.Outputs[k], error = "output or reference missing" });
                allOk = false;
                continue;
            }

            var actual = outputs[gi].Data;
            if (manifest.ScoresOnly)
            {
                expected = OutputComparison.ScoreColumn(expected);
                actual = OutputComparison.ScoreColumn(actual);
            }

            if (expected.Length != actual.Length)
            {
                comparisons.Add(new { name = manifest.Outputs[k], error = $"size {actual.Length} vs reference {expected.Length}" });
                allOk = false;
                continue;
            }

            var c = OutputComparison.Compare(manifest.Outputs[k], actual, expected, manifest);
            allOk &= c.Ok;
            worstRms = Math.Max(worstRms, double.IsNaN(c.Rms) ? 1e9 : c.Rms);
            comparisons.Add(c);
        }

        result["outputs"] = comparisons;
        result["parityOk"] = allOk;
        result["worstRms"] = worstRms;
    }

    /// <summary>Run plus a read-back of every output (forces completion); min / median wall time and min GPU time.</summary>
    private void Time(CompiledModel compiled, ComputeGraph graph, RunParameters run)
    {
        var buffers = graph.Outputs.Select(o => (o.Key, Buffer: new byte[(int)o.Value.Type.ByteSize(o.Value.Shape.Elements(run.Symbols))])).ToArray();
        var profiledSegments = compiled.Segments.OfType<IProfiledSegment>().ToArray();
        var wall = new List<double>();
        var gpu = new List<double>();
        var reads = new List<double>();
        var watch = new Stopwatch();
        var warmup = Stopwatch.StartNew();
        int warmupRuns = 0;
        while (warmup.Elapsed.TotalSeconds < arguments.WarmupSeconds)
        {
            compiled.Run(run);
            foreach (var (name, buffer) in buffers)
            {
                compiled.GetOutput(name, buffer);
            }

            warmupRuns++;
        }

        result["warmupRuns"] = warmupRuns;
        var total = Stopwatch.StartNew();
        while (wall.Count < arguments.Runs && (wall.Count < arguments.MinRuns || total.Elapsed.TotalSeconds < arguments.BudgetSeconds))
        {
            if (arguments.VaryInput)
            {
                SetVariedInputs(compiled, wall.Count + 1);
            }

            watch.Restart();
            compiled.Run(run);
            double ran = watch.Elapsed.TotalMilliseconds;
            foreach (var (name, buffer) in buffers)
            {
                compiled.GetOutput(name, buffer);
            }

            wall.Add(watch.Elapsed.TotalMilliseconds);
            reads.Add(wall[^1] - ran);
            if (profiledSegments.Length > 0)
            {
                gpu.Add(profiledSegments.Sum(s => s.LastGpuMs));
            }
        }

        result["earlyRunsMs"] = wall.Take(5).Select(ms => Math.Round(ms, 3)).ToArray();
        wall.Sort();
        result["minMs"] = Math.Round(wall[0], 3);
        result["medMs"] = Math.Round(wall[wall.Count / 2], 3);
        // Nearest-rank p90 (bench/s1491/common.py percentile uses the same rule).
        result["p90Ms"] = Math.Round(wall[Math.Clamp((int)Math.Ceiling(0.9 * wall.Count), 1, wall.Count) - 1], 3);
        result["runs"] = wall.Count;
        reads.Sort();
        result["readMinMs"] = Math.Round(reads[0], 3);
        if (gpu.Count > 0)
        {
            gpu.Sort();
            result["gpuMinMs"] = Math.Round(gpu[0], 3);
            result["gpuMedMs"] = Math.Round(gpu[gpu.Count / 2], 3);
        }
    }

    private void Profile(CompiledModel compiled, RunParameters run)
    {
        var profiledSegments = compiled.Segments.OfType<IProfiledSegment>().ToArray();
        foreach (var segment in profiledSegments)
        {
            segment.Profile = true;
            segment.ResetProfile();
        }

        for (int i = 0; i < ProfileRuns; i++)
        {
            compiled.Run(run);
        }

        result["profile"] = string.Join("\n", profiledSegments.Select(s => s.ProfileReport(ProfileTop)));
    }

    /// <summary>Ops of the nodes placed on the fallback device (views excluded), with their count and the main device's refusal.</summary>
    private static Dictionary<string, string> FallbackOps(PlacementPlan plan, IComputeDevice device)
        => plan.Segments.Where(s => s.DeviceSlot != 0).SelectMany(s => s.Nodes).Where(n => n.Op.Category != OpCategory.View)
            .GroupBy(n => n.Op.Name)
            .ToDictionary(g => g.Key, g => $"{g.Count()}x: {Truncate(device.Supports(g.First()).Reason, 160)}");

    /// <summary>Profiled runs (env ONNXBENCH_PROFILE_RUNS, default 3); more give steadier per-kernel minimums on a shared GPU.</summary>
    private static int ProfileRuns => int.TryParse(Environment.GetEnvironmentVariable("ONNXBENCH_PROFILE_RUNS"), out var n) && n > 0 ? n : 3;

    /// <summary>Rows of the per-kernel profile (env ONNXBENCH_PROFILE_TOP, default 40).</summary>
    private static int ProfileTop => int.TryParse(Environment.GetEnvironmentVariable("ONNXBENCH_PROFILE_TOP"), out var n) && n > 0 ? n : 40;

    private static string Truncate(string? s, int n = 600) => s is null ? "" : s.Length > n ? s[..n] + "..." : s;
}
