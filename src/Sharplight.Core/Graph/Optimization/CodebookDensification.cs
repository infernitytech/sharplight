using System.Runtime.CompilerServices;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Chooses per placement between the codebook form of AQLM weights and their dense (dequantized) form (#630): every
/// <c>CodebookMatMul</c> becomes a <c>MatMul</c> on the weight's dense fallback when the placement's accelerators are all integrated GPUs
/// and the graph's weights fit their memory in dense form. On an iGPU the codebook kernels' random reads from 1 MiB codebooks miss the
/// small caches: TinyLlama-1.1B AQLM 1x16 decodes 3.4 tok/s with the codebook form on the Ryzen 9950X iGPU (RADV) against 18.2 dense
/// (benchmarks §243.4, §243.6). Discrete GPUs and the CPU keep the codebook form (1.2x / 2.3x the dense path there).
/// <c>SHARPLIGHT_AQLM_DENSE=1</c> takes the dense form on every placement, <c>=0</c> never (the codebook form also on integrated GPUs).
/// </summary>
internal static class CodebookDensification
{
    /// <summary>Share of the accelerators' memory budget the dense weights and states may take (the rest: activations, KV growth, drivers).</summary>
    internal const double BudgetShare = 0.8;

    /// <summary>
    /// The dense weight of each codes tensor: recorded where the dense weight is made (<see cref="CodebookWeight.ToDense"/>, a package's
    /// WCBK section) and where <see cref="GraphBuilder.MatMul"/> emits a codebook product for it, so graphs built by the builder and graphs
    /// read from packages both find it.
    /// </summary>
    private static readonly ConditionalWeakTable<WeightInfo, WeightInfo> s_denseOf = [];

    /// <summary><c>SHARPLIGHT_AQLM_DENSE</c>: true = dense everywhere, false = never, null = by placement.</summary>
    internal static bool? Override => FeatureToggles.ReadBool("SHARPLIGHT_AQLM_DENSE");

    /// <summary>Records that <paramref name="codes"/> (of a codebook product) belong to the dense weight <paramref name="dense"/>.</summary>
    internal static void Remember(WeightInfo codes, WeightInfo dense) => s_denseOf.AddOrUpdate(codes, dense);

    /// <summary>
    /// The graph with its codebook products on the dense weights when <paramref name="placement"/> calls for it (see the type), or
    /// <paramref name="graph"/> itself. Products whose dense weight is unknown (codes not from a <see cref="CodebookWeight"/>) stay.
    /// </summary>
    public static ComputeGraph Apply(ComputeGraph graph, PlacementOptions placement) => Apply(graph, placement, Override);

    /// <summary><see cref="Apply(ComputeGraph, PlacementOptions)"/> with the override given (true = dense, false = codebook, null = by placement).</summary>
    internal static ComputeGraph Apply(ComputeGraph graph, PlacementOptions placement, bool? dense)
    {
        var products = graph.Nodes.Where(n => n.Op.Name == "CodebookMatMul" && n.Inputs.Length == 4 && n.Writes.Length == 0
            && n.Inputs[1].Weight is { } codes && s_denseOf.TryGetValue(codes, out _)).ToList();
        if (products.Count == 0)
        {
            return graph;
        }

        var log = placement.Compile.EffectiveTimingLog;
        if (dense is { } forced)
        {
            if (!forced)
            {
                return graph;
            }

            log?.Invoke($"[load] '{graph.Name}': {products.Count} codebook products on their dense weights (SHARPLIGHT_AQLM_DENSE=1)");
            return Rewrite(graph, products);
        }

        var accelerators = placement.Devices.Select(s => s.Device).Where(d => d.Info.Kind != DeviceKind.Cpu).Distinct().ToList();
        if (accelerators.Count == 0 || accelerators.Any(d => d.Info.Kind != DeviceKind.IntegratedGpu))
        {
            return graph;
        }

        var rewritten = Rewrite(graph, products);
        long need = Bytes(rewritten, placement.Compile);
        long budget = (long)(accelerators.Sum(d => Math.Max(0, d.AvailableMemory - placement.DeviceReserveBytes)) * BudgetShare);
        if (need > budget)
        {
            log?.Invoke($"[load] '{graph.Name}': codebook products kept on {accelerators[0].Info.Name}: dense weights and states take {need >> 20} MiB "
                + $"of a {budget >> 20} MiB budget");
            return graph;
        }

        log?.Invoke($"[load] '{graph.Name}': {products.Count} codebook products on their dense weights on the integrated GPU {accelerators[0].Info.Name} "
            + $"({need >> 20} of {budget >> 20} MiB)");
        return rewritten;
    }

    /// <summary>Bytes of the graph's weights (those not already resident) and states.</summary>
    private static long Bytes(ComputeGraph graph, CompileOptions compile)
    {
        var weights = new HashSet<WeightInfo>(ReferenceEqualityComparer.Instance);
        long bytes = 0;
        foreach (var v in graph.Weights)
        {
            if (v.Weight is { } w && weights.Add(w) && compile.SharedWeights?.IsResident(w) != true)
            {
                bytes += w.ByteSize;
            }
        }

        return bytes + graph.States.Where(v => v.State is not null).Sum(v => PlacementPlanner.StateBytes(v.State!, compile));
    }

    private static ComputeGraph Rewrite(ComputeGraph graph, List<Node> products)
    {
        var rewriter = new GraphRewriter(graph);
        var values = new Dictionary<WeightInfo, Value>(ReferenceEqualityComparer.Instance);
        foreach (var v in graph.Weights)
        {
            if (v.Weight is { } known)
            {
                values.TryAdd(known, v);
            }
        }

        foreach (var n in products)
        {
            var dense = s_denseOf.TryGetValue(n.Inputs[1].Weight!, out var d) ? d : throw new InvalidOperationException($"No dense weight for {n.Inputs[1]}.");
            if (!values.TryGetValue(dense, out var w))
            {
                values[dense] = w = rewriter.NewWeight(dense);
            }

            if (!rewriter.TryRewrite(n, StandardOps.MatMul, n.Attributes, [n.Inputs[0], w]))
            {
                throw new InvalidOperationException($"Codebook densification: the dense product of {n.Output} does not give its shape.");
            }
        }

        return rewriter.Build();
    }
}
