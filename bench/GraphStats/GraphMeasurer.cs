using System.Reflection;
using System.Text.RegularExpressions;
using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Import.Onnx;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Bench.GraphStats;

/// <summary>Imports a model with the graph optimizer off and on and measures each graph set: nodes by op, compiled CPU steps.</summary>
internal sealed partial class GraphMeasurer(ModelLoader loader, IComputeDevice cpu, int batch, double maxCompileWeightGb)
{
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
            return Measure(graphs, definition.WeightBytes);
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

    private PhaseStats Measure(ComputeGraph[] graphs, long weightBytes)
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
            foreach (var graph in graphs)
            {
                using var compiled = CompiledModel.Compile(graph, new PlacementOptions
                {
                    Devices = [new DeviceSlot { Device = cpu }],
                    Compile = new CompileOptions { SymbolBounds = Bounds(graph), WeightWarmup = false },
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
            }

            stats.Kernels = kernels;
            stats.Segments = segments;
        }
        catch (Exception e)
        {
            stats.KernelNote = "compile failed: " + FirstLine(e);
            stats.KernelKinds.Clear();
        }

        return stats;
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
