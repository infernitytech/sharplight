using System.Runtime.InteropServices;
using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// <see cref="SpirvPortability.Rewrite"/> on real kernels, without a device: SPIRV-Cross (MoltenVK) forwards loads of workgroup memory past a later
/// barrier into their use, so attention's <c>main</c> read its reduction slots after the barrier that lets other threads overwrite them (#967).
/// Each such load must reach its uses only through an <c>OpCopyObject</c>, which SPIRV-Cross evaluates where the load is.
/// </summary>
public sealed class SpirvPortabilityTests
{
    private const ushort OpTypePointer = 32, OpLoad = 61, OpCopyObject = 83, OpControlBarrier = 224;
    private const uint Workgroup = 4;

    /// <summary>The bidirectional windowed form of `main` that FullAttentionTests.SplitHalfLargeMagnitudes(windowed) runs on MoltenVK.</summary>
    private const string WindowedMain = "SG=32 PAGED=0 PAGE_BS=1 PAGE_MB=1 MULTI_SEQ=0 SLOT_CTX=0 HQ=4 HKV=4 D=64 DV=64 VRS=64 QS0=256 QS1=64 SCALE=0.125 "
        + "KV_F16=0 KV_FMT=0 FULL_ATTN=1 RT_N_PAST=0 WINDOW=40 CHUNK=0 HAS_SOFTCAP=0 SOFTCAP=1.0 HAS_SINKS=0 SINK_ROWS=0 SPANS=0 CAUSAL=0 CROSS_ATTN=0 "
        + "SELECTED=0 SEL_HEADS=1 SEQ_ROWS=0 SEQ_KEYS=0 HAS_MASK=0 MASK_PER_ROW=0 HAS_ALIBI=0 HAS_POS_BIAS=0 REL_BIAS=0 DIS_BIAS=0 DIS_RANGE=0 "
        + "COMP_ATTN=0 KV_COMP=1 COMP_SLOT_CTX=0 KERNEL_MAIN=1";

    [Fact]
    public void WorkgroupLoadsReachTheirUsesThroughACopy()
    {
        var macros = WindowedMain.Split(' ').Select(x => x.Split('=')).ToDictionary(x => x[0], x => x[1], StringComparer.Ordinal);
        byte[] code = new SlangCompiler().CompileLibrary("attention.slang", "main", ShaderTarget.SpirV, macros, null, TestContext.Current.CancellationToken).Code;
        Assert.True(Count(Words(code), OpControlBarrier) > 0);
        var before = WorkgroupLoads(Words(code));
        Assert.NotEmpty(before);
        Assert.All(before, load => Assert.NotEqual(OpCopyObject, load.OnlyUse));

        var rewritten = Words(SpirvPortability.Rewrite(code));
        var after = WorkgroupLoads(rewritten);
        Assert.Equal(before.Count, after.Count);
        Assert.All(after, load => Assert.Equal(OpCopyObject, load.OnlyUse));

        // The copies take the loads' old ids; the loads' new ids are fresh (below the new bound, defined once).
        Assert.Equal(before.Select(l => l.Id).Order(), CopiesOf(rewritten, after.Select(l => l.Id)).Order());
        var loadIds = Instructions(rewritten).Where(i => i.Op is OpLoad or OpCopyObject).Select(i => i.Operands[1]).ToList();
        Assert.Equal(loadIds.Count, loadIds.Distinct().Count());
        Assert.All(after, l => Assert.True(l.Id < rewritten[3] && l.Id >= Words(code)[3], $"load id {l.Id} is not fresh"));
    }

    [Fact]
    public void KernelsWithoutBarriersKeepTheirLoads()
    {
        // `combine` (merges split-K partials) has no barriers: its loads stay as compiled.
        var macros = (WindowedMain.Replace("KERNEL_MAIN=1", "SPLITS=2 KERNEL_COMBINE=1", StringComparison.Ordinal)).Split(' ').Select(x => x.Split('='))
            .ToDictionary(x => x[0], x => x[1], StringComparer.Ordinal);
        byte[] code = new SlangCompiler().CompileLibrary("attention.slang", "combine", ShaderTarget.SpirV, macros, null, TestContext.Current.CancellationToken).Code;
        Assert.Equal(0, Count(Words(code), OpControlBarrier));
        Assert.Equal(Count(Words(code), OpCopyObject), Count(Words(SpirvPortability.Rewrite(code)), OpCopyObject));
    }

    private static uint[] Words(byte[] code) => MemoryMarshal.Cast<byte, uint>(code.AsSpan()).ToArray();

    private static IEnumerable<(ushort Op, uint[] Operands)> Instructions(uint[] words)
    {
        for (int at = 5; at < words.Length;)
        {
            int count = (int)(words[at] >> 16);
            yield return ((ushort)words[at], words.AsSpan(at + 1, count - 1).ToArray());
            at += count;
        }
    }

    /// <summary>The result ids of the OpCopyObjects of <paramref name="loads"/>.</summary>
    private static IEnumerable<uint> CopiesOf(uint[] words, IEnumerable<uint> loads)
    {
        var set = loads.ToHashSet();
        return Instructions(words).Where(i => i.Op == OpCopyObject && set.Contains(i.Operands[2])).Select(i => i.Operands[1]);
    }

    private static int Count(uint[] words, ushort op) => Instructions(words).Count(i => i.Op == op);

    /// <summary>The result id of types, constants and instructions with a result type (word 1) and id (word 2).</summary>
    private static uint? ResultId(ushort op, uint[] operands)
    {
        bool hasResultType = op > 39 && op is not (>= 71 and <= 78) and not (>= 330 and <= 332) and not (5632 or 5633)
            and not (56 or 62 or 63 or 64 or 224 or 225 or 228 or (>= 246 and <= 257));
        return op switch
        {
            >= 19 and <= 39 when operands.Length > 0 => operands[0],   // types, constants
            _ when hasResultType && operands.Length >= 2 => operands[1],
            _ => null,
        };
    }

    /// <summary>Every load from workgroup memory with the opcode of its only use (0 when it has several or none).</summary>
    private static List<(uint Id, ushort OnlyUse)> WorkgroupLoads(uint[] words)
    {
        var pointerTypes = new HashSet<uint>();
        var pointers = new HashSet<uint>();
        var loads = new List<uint>();
        var instructions = Instructions(words).ToList();
        foreach (var (op, operands) in instructions)
        {
            if (op == OpTypePointer && operands[1] == Workgroup)
            {
                pointerTypes.Add(operands[0]);
            }
            else if (op != OpLoad && operands.Length >= 2 && pointerTypes.Contains(operands[0]) && ResultId(op, operands) is { } id)
            {
                pointers.Add(id);
            }
            else if (op == OpLoad && pointers.Contains(operands[2]))
            {
                loads.Add(operands[1]);
            }
        }

        return [.. loads.Select(id =>
        {
            var uses = instructions.Where(i => i.Operands.Skip(ResultId(i.Op, i.Operands) is null ? 0 : 2).Contains(id)).ToList();
            return (id, uses.Count == 1 ? uses[0].Op : (ushort)0);
        })];
    }
}
