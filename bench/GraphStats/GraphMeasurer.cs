using System.Reflection;
using System.Text.RegularExpressions;
using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Import.Onnx;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Bench.GraphStats;

/// <summary>Imports a model with the graph optimizer off and on and measures each graph set: nodes by op, compiled CPU steps.</summary>
internal sealed partial class GraphMeasurer(ModelLoader loader, IComputeDevice cpu, int batch, double maxCompileWeightGb, int timedRuns = 0, bool compare = false, string? dumpDirectory = null)
{
    /// <summary>The f32 outputs of the unoptimized graph (<c>--compare</c>), by graph and output name.</summary>
    private readonly Dictionary<string, float[]> _reference = [];

    private static readonly PropertyInfo? s_ops = typeof(CpuProvider).Assembly.GetType("Sharplight.Cpu.CpuCompiledSegment")
        ?.GetProperty("Ops", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);

    /// <summary>Measures a model; the exception of a failed import is left to the caller.</summary>
    public ModelStats Measure(ModelSpec spec, string path)
    {
        var stats = new ModelStats { Name = spec.Name, Path = spec.Path, Group = spec.Group };
        stats.Import = MeasureOne(spec, path, optimize: false, out string importer);
        stats.Importer = importer;
        stats.Optimized = MeasureOne(spec, path, optimize: true, out _);
        return stats;
    }

    private PhaseStats MeasureOne(ModelSpec spec, string path, bool optimize, out string importer)
    {
        ModelDefinition? definition = null;
        try
        {
            if (spec.Importer == "onnx")
            {
                var source = OnnxImporter.Open(path, OnnxOptions(spec));
                importer = source.Format;
                definition = OnnxGraphAdapter.Build(source, optimize);
            }
            else
            {
                var set = loader.Open(path);
                importer = set.Primary.Format;
                definition = loader.Build(set, new AdapterOptions { OptimizeGraphs = optimize });
            }

            var graphs = spec.Importer == "onnx" ? [definition.Graph(OnnxGraphAdapter.MainGraph)] : definition.Graphs.Values.ToArray();
            if (dumpDirectory is not null)
            {
                Directory.CreateDirectory(dumpDirectory);
                File.WriteAllLines(Path.Combine(dumpDirectory, $"{spec.Name}.{(optimize ? "optimized" : "import")}.txt"),
                    graphs.SelectMany(g => g.DumpLines()).Select(l => new string(' ', 2 * l.Depth) + l.Text));
            }

            bool onnx = spec.Importer == "onnx";
            return Measure(graphs, definition.WeightBytes, time: optimize && onnx && timedRuns > 0, outputs: compare && onnx ? optimize ? 2 : 1 : 0, spec.Name);
        }
        finally
        {
            if (definition is not null)
            {
                foreach (var resource in definition.OwnedResources)
                {
                    resource.Dispose();
                }
            }
        }
    }

    /// <summary>
    /// Counts nodes and compiled CPU steps of <paramref name="graphs"/>; times them with <paramref name="time"/>; <paramref name="outputs"/> 1 keeps
    /// their outputs as the reference of <paramref name="model"/> (<c>--compare</c>, unoptimized graph), 2 prints their difference to it.
    /// </summary>
    private PhaseStats Measure(ComputeGraph[] graphs, long weightBytes, bool time, int outputs, string model)
    {
        var stats = new PhaseStats { Graphs = graphs.Length };
        foreach (var node in graphs.SelectMany(g => g.Nodes))
        {
            stats.Nodes++;
            stats.Ops[node.Op.Name] = stats.Ops.GetValueOrDefault(node.Op.Name) + 1;
        }

        if (weightBytes > maxCompileWeightGb * (1L << 30))
        {
            stats.KernelNote = $"not compiled: {weightBytes / (double)(1L << 30):F1} GiB of weights exceed --max-compile-gb";
            return stats;
        }

        if (s_ops is null)
        {
            stats.KernelNote = "CpuCompiledSegment.Ops not found";
            return stats;
        }

        try
        {
            int kernels = 0;
            int segments = 0;
            double milliseconds = 0;
            foreach (var graph in graphs)
            {
                var bounds = Bounds(graph);
                using var compiled = CompiledModel.Compile(graph, new PlacementOptions
                {
                    Devices = [new DeviceSlot { Device = cpu }],
                    Compile = new CompileOptions { SymbolBounds = bounds, WeightWarmup = false },
                    DeviceReserveBytes = 128L << 20,
                });
                foreach (var segment in compiled.Segments)
                {
                    segments++;
                    var ops = (System.Collections.IEnumerable)s_ops.GetValue(segment)!;
                    foreach (var op in ops)
                    {
                        kernels++;
                        string kind = op.GetType().Name;
                        stats.KernelKinds[kind] = stats.KernelKinds.GetValueOrDefault(kind) + 1;
                    }
                }

                if (time)
                {
                    milliseconds += Time(compiled, graph, bounds);
                }

                if (outputs > 0)
                {
                    CompareOutputs(compiled, graph, bounds, outputs == 2, model);
                }
            }

            stats.Kernels = kernels;
            stats.Segments = segments;
            stats.CpuMs = time ? milliseconds : null;
        }
        catch (Exception e)
        {
            stats.KernelNote = "compile failed: " + FirstLine(e);
            stats.KernelKinds.Clear();
        }

        return stats;
    }

    /// <summary>
    /// Median milliseconds of one run of <paramref name="compiled"/> over the <c>--time</c> runs after two warm-up runs, with every
    /// symbol at its bound, float inputs random in [-1, 1) and integer inputs 1 (valid token ids, attention masks that keep every key).
    /// </summary>
    private double Time(CompiledModel compiled, ComputeGraph graph, Dictionary<string, long> bounds)
    {
        var parameters = new RunParameters();
        foreach (var (symbol, value) in bounds)
        {
            parameters.Symbols[symbol] = value;
        }

        SetInputs(compiled, graph, parameters, maskPadding: false);
        var times = new double[timedRuns];
        for (int run = -2; run < timedRuns; run++)
        {
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            compiled.Run(parameters);
            if (run >= 0)
            {
                times[run] = System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            }
        }

        Array.Sort(times);
        return times[timedRuns / 2];
    }

    /// <summary>
    /// Float inputs random in [-1, 1), integer inputs 1; with <paramref name="maskPadding"/> integer inputs named <c>*mask*</c> drop their last
    /// quarter (0: padding keys and queries).
    /// </summary>
    private static void SetInputs(CompiledModel compiled, ComputeGraph graph, RunParameters parameters, bool maskPadding)
    {
        var random = new Random(1527);
        foreach (var input in graph.Inputs.Where(v => v.Kind == ValueKind.Input))
        {
            long elements = input.Shape.Elements(parameters.Symbols);
            var bytes = new byte[input.Type.ByteSize(elements)];
            if (input.Type == Tensors.DataType.F32)
            {
                var floats = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
                for (int i = 0; i < floats.Length; i++)
                {
                    floats[i] = (float)((random.NextDouble() * 2) - 1);
                }
            }
            else if (input.Type == Tensors.DataType.I32)
            {
                var ints = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, int>(bytes.AsSpan());
                ints.Fill(1);
                long last = input.Shape.Rank == 0 || input.Shape[-1].IsSymbolic ? 0 : input.Shape[-1].Fixed;
                if (maskPadding && input.Name.Contains("mask", StringComparison.OrdinalIgnoreCase) && last >= 4)
                {
                    for (int i = 0; i < ints.Length; i++)
                    {
                        ints[i] = i % last < last * 3 / 4 ? 1 : 0;
                    }
                }
            }

            compiled.SetInput(input, bytes);
        }
    }

    /// <summary>
    /// <c>--compare</c>: runs <paramref name="compiled"/> once on fixed inputs (masks with padding) and keeps its f32 outputs as the reference,
    /// or prints the largest absolute difference of each output to the reference.
    /// </summary>
    private void CompareOutputs(CompiledModel compiled, ComputeGraph graph, Dictionary<string, long> bounds, bool against, string model)
    {
        var parameters = new RunParameters();
        foreach (var (symbol, value) in bounds)
        {
            parameters.Symbols[symbol] = value;
        }

        SetInputs(compiled, graph, parameters, maskPadding: true);
        compiled.Run(parameters);
        foreach (var (name, value) in graph.Outputs)
        {
            if (value.Type != Tensors.DataType.F32)
            {
                continue;
            }

            var values = new float[compiled.OutputShape(name, parameters).Aggregate(1L, (a, b) => a * b)];
            compiled.GetOutput(name, System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
            string key = graph.Name + "/" + name;
            if (!against)
            {
                _reference[key] = values;
                continue;
            }

            if (!_reference.TryGetValue(key, out var reference) || reference.Length != values.Length)
            {
                Console.WriteLine($"[{model}] {name}: no reference of the same size");
                continue;
            }

            double maxDiff = 0;
            double maxRef = 0;
            for (int i = 0; i < values.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(values[i] - reference[i]));
                maxRef = Math.Max(maxRef, Math.Abs(reference[i]));
            }

            Console.WriteLine(FormattableString.Invariant($"[{model}] {name}: max |optimized - import| {maxDiff:E2} (max |import| {maxRef:E2})"));
        }
    }

    /// <summary>Batch for the ONNX batch symbol, a small value for any other symbol the options do not bound.</summary>
    private Dictionary<string, long> Bounds(ComputeGraph graph)
    {
        var bounds = new Dictionary<string, long> { [OnnxGraphAdapter.BatchSymbol] = batch };
        var defaults = new CompileOptions();
        foreach (var (symbol, _) in graph.DynamicSymbols)
        {
            if (SymbolName().IsMatch(symbol) && !defaults.HasBound(symbol) && !bounds.ContainsKey(symbol))
            {
                bounds[symbol] = 64;
            }
        }

        return bounds;
    }

    private OnnxImportOptions OnnxOptions(ModelSpec spec)
    {
        var options = new OnnxImportOptions();
        foreach (var (name, values) in spec.Constants ?? [])
        {
            options.ConstantInputs[name] = values;
        }

        // OnnxExec.OptionsFor: whisper-style attention reshapes need a fixed batch.
        foreach (var (name, shape) in spec.Shapes ?? [])
        {
            options.InputShapes[name] = spec.FixBatch || spec.Name.StartsWith("whisper", StringComparison.Ordinal)
                ? shape.Select(d => d < 0 ? batch : d).ToArray() : shape;
        }

        return options;
    }

    /// <summary>The first line of an exception's message, with its type.</summary>
    public static string FirstLine(Exception e)
    {
        string message = e.Message.Split('\n', 2)[0].Trim();
        return $"{e.GetType().Name}: {message}";
    }

    [GeneratedRegex(@"^\w+$")]
    private static partial Regex SymbolName();
}
