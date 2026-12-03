using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Bytes the detached weight prefetch takes by default: about the DRAM traffic of the window between the end of a decode layer's
    /// q / k / v matvec and the start of its output projection (~3.5 µs of batch + attention, in which DRAM is idle) at the RTX PRO 4500's
    /// ~800 GB/s; one block's bulk prefetches drain at ~270 GB/s, so the launch outlasts the window (§261.1: 25-50 % of o_proj's 5.3 MB
    /// gave the best step, -0.6 %).
    /// </summary>
    private const long WeightPrefetchBytes = 2L << 20;

    /// <summary>
    /// Blocks of the prefetch launch: two drain the bytes fast enough to land mostly before the matvec starts; more compete with the
    /// chain's and the matvec's own reads (phi-3.5-mini q4f16 on the RTX PRO 4500, §299: 1 block -0.1 %, 2 blocks -0.5 % per step).
    /// </summary>
    private const int WeightPrefetchBlocks = 2;

    /// <summary>
    /// Most rows of a step the prefetch runs for: at 5-8 rows (K-quant skinny GEMMs on CUDA) Qwen3-8B Q4_K_M steps were 0.5-0.7 % slower
    /// with it, at 1-2 rows 0.9 % faster, at 4 even (§299).
    /// </summary>
    private const long WeightPrefetchMaxRows = 4;

    /// <summary>Smallest weight the prefetch is emitted for (a smaller one's matvec is not bandwidth-bound for long enough to gain).</summary>
    private const long WeightPrefetchMinWeightBytes = 2L << 20;

    /// <summary>
    /// The detached L2 prefetch of a decode matvec's weight (#568, benchmarks §261): when <paramref name="n"/> reads the output of an
    /// attention (directly or through views), an extra launch (<c>weight_prefetch.cu</c>, <see cref="KernelLaunch.Detached"/>) starts after
    /// the launch before the attention chain (<see cref="ChainStart"/>) and prefetches the first bytes of the weight into L2 while the latency-bound attention
    /// chain leaves DRAM idle. Nothing waits for it but the end of the step (CUDA graph edges); providers that cannot run it so skip it.
    /// CUDA C++ targets with bulk copies (compute capability 9.0 and later; the provider runs it in captured graphs only); decode rows only
    /// (<see cref="WeightPrefetchMaxRows"/>). Outputs never change: the launch writes nothing. <c>SHARPLIGHT_CUDA_WEIGHT_PREFETCH=0</c> turns it off.
    /// </summary>
    private void EmitWeightPrefetch(Node n, MatMulPlan plan)
    {
        if (DiagnosticSwitches.WeightPrefetchKiB == 0 || !_compiler.CompilesCuda(_opt.Target) || !_opt.Has(DeviceFeatures.TensorCopies)
            || plan.W.Buffer.Kind != BufferKind.Weight)
        {
            return;
        }

        long weightBytes = plan.W.MaxBytes;
        if (weightBytes < WeightPrefetchMinWeightBytes || AttentionBehind(n.Inputs[0]) is not { } attention
            || ChainStart(attention) is not { Count: > 0 } start)
        {
            return;
        }

        long bytes = DiagnosticSwitches.WeightPrefetchKiB is { } kib ? kib << 10 : WeightPrefetchBytes;
        bytes = Math.Min(Math.Min(bytes, weightBytes / 2), uint.MaxValue) & ~15L;
        if (bytes <= 0)
        {
            return;
        }

        uint blocks = (uint)Math.Max(1, DiagnosticSwitches.WeightPrefetchBlocks ?? WeightPrefetchBlocks);
        var kernel = _compiler.CompileCuda("weight_prefetch.cu", "", "weight_prefetch", 32, 0, _opt.Target, Macros(), _opt.Cache, null, _opt.Compile.CancellationToken);
        var outer = _launchCondition;
        _launches.Add(new KernelLaunch
        {
            Name = $"weight prefetch {n.Output.Name} {bytes >> 10} KiB",
            Variants = [new KernelVariant(b => (outer?.Invoke(b) ?? true) && plan.RowCount(b) <= WeightPrefetchMaxRows, kernel, _ => new Grid(blocks))],
            Args = [new PointerArg(plan.W.Buffer, plan.W.ByteOffset), new UIntArg((uint)bytes)],
            Reads = [],
            Writes = [],
            Nodes = [n],
            StartsAfter = start,
            Detached = true,
        });
    }

    /// <summary>The attention node <paramref name="v"/> is the output of, looking through reshapes, or null.</summary>
    private static Node? AttentionBehind(Value v)
    {
        for (var producer = v.Producer; producer is not null; producer = producer.Inputs.Length > 0 ? producer.Inputs[0].Producer : null)
        {
            switch (producer.Op.Name)
            {
                case "CachedAttention" or "Attention":
                    return producer;
                case "Reshape":
                    continue;
                default:
                    return null;
            }
        }

        return null;
    }

    /// <summary>
    /// The launches the prefetch for a matvec behind <paramref name="attention"/> starts after: those before the latency-bound chain that
    /// leads to the matvec. These are the launches writing the attention's query (<see cref="WritersBefore"/>: a matvec and its prompt-sized
    /// alternatives), or, when they are launches of elementwise work (the rotary / present-key batch of a decode step), the writers of what
    /// they read (the q / k / v matvec), so that the prefetch overlaps that batch too: started after the batch, it began only ~1.3 µs before
    /// the matvec and gained nothing (§299). Empty when no launch of this program writes the query (it comes from another segment).
    /// </summary>
    private List<KernelLaunch> ChainStart(Node attention)
    {
        int end = _launches.FindIndex(l => l.Nodes.Contains(attention));
        if (end < 0)
        {
            return [];
        }

        var writers = WritersBefore([Range(Ref(attention.Inputs[0]))], end);
        if (writers.Count == 0 || writers.Any(i => _launches[i].Nodes.Any(IsMatMulNode)))
        {
            return [.. writers.Select(i => _launches[i])];
        }

        var earlier = WritersBefore([.. writers.SelectMany(i => _launches[i].Reads)], writers.Min());
        return [.. (earlier.Count > 0 ? earlier : writers).Select(i => _launches[i])];
    }

    private static bool IsMatMulNode(Node node) => node.Op.Name is "MatMul" or "MatMulId" or "CodebookMatMul";

    /// <summary>Most launches <see cref="WritersBefore"/> returns.</summary>
    private const int MaxChainStartWriters = 16;

    /// <summary>
    /// Indices of the launches before <paramref name="end"/> that write the value now in <paramref name="ranges"/>: walking back, every launch
    /// writing bytes of them (alternative launches of one producer run under different row conditions, so the latest alone may never run
    /// at decode), up to the first one that reads them (a reader of whatever the bytes held before, or an in-place writer, which is taken).
    /// </summary>
    private List<int> WritersBefore(IReadOnlyList<BufferRange> ranges, int end)
    {
        var writers = new List<int>();
        for (int i = end - 1; i >= 0 && writers.Count < MaxChainStartWriters; i--)
        {
            var launch = _launches[i];
            if (launch.Detached)
            {
                continue;
            }

            if (launch.Writes.Any(w => ranges.Any(w.Overlaps)))
            {
                writers.Add(i);
            }

            if (launch.Reads.Any(r => ranges.Any(r.Overlaps)))
            {
                break;
            }
        }

        return writers;
    }
}
