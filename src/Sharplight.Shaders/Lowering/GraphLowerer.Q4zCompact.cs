using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>True for Q4Z_G32 weights in their stored blocks or in the compact layout (<see cref="ShaderTypes.Q4Z_G32C"/>), which take the same kernels.</summary>
    private static bool IsQ4zG32(DataType type) => type == DataType.Q4Z_G32 || type == ShaderTypes.Q4Z_G32C;

    /// <summary>Tests: <c>SHARPLIGHT_Q4Z_MOE_COMPACT</c> for the current async flow (feature toggles are read once per process).</summary>
    internal static readonly AsyncLocal<bool?> Q4zMoeCompactOverride = new();

    /// <summary>
    /// True when the Q4Z_G32 matrix <paramref name="w"/> (the buffer's weight) of <paramref name="weight"/> takes <see cref="WeightRepack.Q4zG32Compact"/>
    /// (#2344): on a target that compiles CUDA C++, where every reader in the segment reads it as a MatMul weight
    /// (<see cref="CompactQ4zReaders"/>). Its readers are then the int-dot matvec (<c>mmvq.slang</c>), the K-quant decode GEMM
    /// (<c>gemm_kq_native.cu</c> <c>KQ_FMT</c> 161), the int8 MMA GEMM (<c>gemm_mmq_native.cu</c> <c>MQN_FMT</c> 161, raw ring and staged
    /// form), the generated int8 GEMM (<c>mmq.slang</c>) and every decoding kernel (<c>load8</c>, <c>gemm_cm2</c>'s f16 decode), all of which
    /// read the compact blocks.
    /// </summary>
    private bool CompactQ4zWeight(Value weight, WeightInfo w)
        => _compiler.CompilesCuda(_opt.Target) && CompactQ4zReaders(w, _seg.Nodes, v => v == weight, _opt.Compile);

    /// <summary>
    /// The device-independent part of <see cref="CompactQ4zWeight"/>: the switches, a Q4Z_G32 [N, K] weight (K % 256 == 0) whose zero points
    /// are integer codes (<see cref="WeightInfo.IntegerZero"/>: AWQ / GPTQ / compressed-tensors), a compilation that does not stream its
    /// weights, and readers among <paramref name="nodes"/> (inputs matching <paramref name="isWeight"/>): at least one, each the weight input
    /// of a MatMul. Routed expert stacks [E, N, K] alike where every reader is the weight input of a MatMulId (#2903,
    /// <c>SHARPLIGHT_Q4Z_MOE_COMPACT=0</c> off): the compact blocks are per row, so an expert is EXPERT_BYTES = N · K / 256 · 148 bytes, and
    /// every expert kernel of the CUDA provider reads them (the int-dot <c>moe_mmvq</c>, the expert-grouped int4 decode GEMM
    /// <c>gemm_q4z_moe_decode.cu</c>, the skinny GEMM and gemm_cm2 through their decode, the expert-grouped int8 MMA GEMM).
    /// </summary>
    internal static bool CompactQ4zReaders(WeightInfo w, IEnumerable<Node> nodes, Func<Value, bool> isWeight, CompileOptions compile)
    {
        if (!DiagnosticSwitches.Q4zCompact || DiagnosticSwitches.NoWeightRepack || compile.StreamWeights || w.Type != DataType.Q4Z_G32 || !w.IntegerZero
            || w.Shape.Rank is not (2 or 3) || w.Shape.Dims.Any(d => d.IsSymbolic) || w.Shape[-1].Fixed % 256 != 0
            || (w.Shape.Rank == 3 && !(Q4zMoeCompactOverride.Value ?? DiagnosticSwitches.Q4zMoeCompact)))
        {
            return false;
        }

        string reader = w.Shape.Rank == 2 ? "MatMul" : "MatMulId";

        bool any = false;
        foreach (var node in nodes)
        {
            for (int i = 0; i < node.Inputs.Length; i++)
            {
                if (!isWeight(node.Inputs[i]))
                {
                    continue;
                }

                if (node.Op.Name != reader || i != 1)
                {
                    return false;
                }

                any = true;
            }
        }

        return any;
    }
}
