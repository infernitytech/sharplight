using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The chunked RWKV-7 kernels (<c>wkv7_chunked.slang</c>) and the token kernel's hand-off form (<c>wkv.slang</c> with
/// <c>SEQ_MAX_ROWS</c>, plain and rollback) compile to SPIR-V, CUDA C++ and Metal without a device, in every form the lowering
/// (GraphLowerer.Wkv.cs) writes: single and multi-sequence, snapshots, 16-bit states, 8 and 16 value channels per scan workgroup.
/// The op tests (<see cref="ChunkedWkv7Tests"/>) need a GPU; this one keeps hosts without one (or without Vulkan) from missing a
/// SPIR-V-only compile error.
/// </summary>
public sealed class ChunkedWkv7KernelCodeTests
{
    private static readonly ShaderTarget[] Targets = [ShaderTarget.SpirV, ShaderTarget.CudaSource, ShaderTarget.Metal];

    [Fact]
    public void ChunkedKernelsCompileToEveryCodeTarget()
    {
        var compiler = new SlangCompiler();
        foreach (var (multi, snapshot, stateFormat, bv) in new[] { (false, false, 0, 8), (false, true, 2, 16), (true, false, 1, 16), (true, true, 0, 8) })
        {
            var macros = Macros(("H", "4"), ("N", "64"), ("BV", $"{bv}"), ("SROWS", "288"), ("MULTI_SEQ", multi ? "1" : "0"),
                ("CHUNK_MIN", multi ? "64" : "0"), ("STATE_FMT", $"{stateFormat}"), ("SNAPSHOT", snapshot ? "1" : "0"));
            foreach (var target in Targets)
            {
                foreach (string entry in new[] { "wkv7_chunk_prep", "wkv7_chunk_scan", "wkv7_chunk_out" })
                {
                    var kernel = compiler.CompileLibrary("wkv7_chunked.slang", entry, target, macros, null, TestContext.Current.CancellationToken);
                    Assert.True(kernel.Code.Length > 0, $"{entry} {target} multi={multi} snapshot={snapshot} state={stateFormat} bv={bv}");
                }
            }
        }
    }

    [Fact]
    public void TokenKernelHandOffCompilesToEveryCodeTarget()
    {
        var compiler = new SlangCompiler();
        foreach (bool rollback in new[] { false, true })
        {
            (string, string)[] rollbackMacros = rollback ? [("ROLLBACK", "1"), ("KR", "4"), ("RW", "320")] : [];
            var macros = Macros([("H", "4"), ("N", "64"), ("LPR", "8"), ("RB", "16"), ("TB", "16"), ("MULTI_SEQ", "1"), ("STATE_FMT", "2"),
                ("SEQ_MAX_ROWS", "63"), .. rollbackMacros]);
            foreach (var target in Targets)
            {
                var kernel = compiler.CompileLibrary("wkv.slang", "wkv7", target, macros, null, TestContext.Current.CancellationToken);
                Assert.True(kernel.Code.Length > 0, $"wkv7 {target} rollback={rollback}");
            }
        }
    }

    private static Dictionary<string, string> Macros(params (string Key, string Value)[] items)
    {
        var d = new Dictionary<string, string>(StringComparer.Ordinal) { ["SG"] = "32" };
        foreach (var (k, v) in items)
        {
            d[k] = v;
        }

        return d;
    }
}
