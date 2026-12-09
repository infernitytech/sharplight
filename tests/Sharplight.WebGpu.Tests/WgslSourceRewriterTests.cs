using Sharplight.Shaders;

namespace Sharplight.WebGpu.Tests;

/// <summary>Rewriting pointer-based Slang for the WGSL target (<see cref="WgslSourceRewriter"/>).</summary>
public sealed class WgslSourceRewriterTests
{
    [Fact]
    public void PointersAndDereferencesAreEmulated()
    {
        string s = WgslSourceRewriter.Rewrite("float* q = p.x + 4;\n*q = 1;\nuint64_t a = uint64_t(q) + 8ull;\n", isPrelude: false);
        Assert.Contains("SlPtr<float> q = p.x + 4;", s, StringComparison.Ordinal);
        Assert.Contains("(q)[0] = 1;", s, StringComparison.Ordinal);
        Assert.Contains("uint a = sl_u64(q) + 8u;", s, StringComparison.Ordinal);
    }

    [Fact]
    public void AStarOpeningAMacroBodyIsADereference()
    {
        string s = WgslSourceRewriter.Rewrite("#define STORE(ptr, value) *(ptr) = (value)\nfloat y = a * (b);\n", isPrelude: false);
        Assert.Contains("#define STORE(ptr, value) ((ptr))[0] = (value)", s, StringComparison.Ordinal);
        Assert.Contains("float y = a * (b);", s, StringComparison.Ordinal);
    }

    [Fact]
    public void AStarAndASpaceOpeningAMacroBodyIsAMultiplication()
    {
        // rows.slang's LNC_W: a factor spliced into the expression the macro is used in.
        string s = WgslSourceRewriter.Rewrite("#define LNC_W(c) * ((c) < D ? w[c] : 0.0)\n", isPrelude: false);
        Assert.Contains("#define LNC_W(c) * ((c) < D ? w[c] : 0.0)", s, StringComparison.Ordinal);
    }

    [Fact]
    public void NullptrBecomesTheNullPointer()
    {
        Assert.Contains("f(SlNull(), 3)", WgslSourceRewriter.Rewrite("f(nullptr, 3);\n", isPrelude: false), StringComparison.Ordinal);
    }

    [Fact]
    public void AtomicSharedReadsInsideAStoredValueAreLoads()
    {
        // sample.slang's window prefix sum (#2131): the right-hand side of `+=` reads the same atomic groupshared array.
        string s = WgslSourceRewriter.Rewrite(
            "groupshared uint hist[64];\nvoid f(uint t) {\n    InterlockedAdd(hist[t], 1u);\n    hist[t] += hist[t + 1];\n    hist[0] = hist[1] + 2;\n}\n",
            isPrelude: false);
        Assert.Contains("groupshared Atomic<uint> hist[64];", s, StringComparison.Ordinal);
        Assert.Contains("hist[t].add(hist[t + 1].load());", s, StringComparison.Ordinal);
        Assert.Contains("hist[0].store(hist[1].load() + 2);", s, StringComparison.Ordinal);
    }

    [Fact]
    public void PointersOfAMacroNamedTypeAreEmulated()
    {
        // nonzero.slang (#2141): RAW is a kernel macro (uint8_t, uint16_t, uint); wgsl_ptr.slang maps the expanded name to the element.
        string s = WgslSourceRewriter.Rewrite(
            "struct NonZeroParams { RAW* x; int* y; uint total; };\nvoid f(const RAW* a, uint n) {\n    STATE_T* st = p.state + n;\n    uint z = WG * n;\n}\n",
            isPrelude: false);
        Assert.Contains("struct NonZeroParams { SlPtr<SL_PTR_ELEM(RAW)> x; SlPtr<int> y; uint total; };", s, StringComparison.Ordinal);
        Assert.Contains("void f(const SlPtr<SL_PTR_ELEM(RAW)> a, uint n)", s, StringComparison.Ordinal);
        Assert.Contains("    SlPtr<SL_PTR_ELEM(STATE_T)> st = p.state + n;", s, StringComparison.Ordinal);
        Assert.Contains("uint z = WG * n;", s, StringComparison.Ordinal);
    }

    [Fact]
    public void TemplateParametersAndMultiplicationsAreNotMacroPointers()
    {
        string s = WgslSourceRewriter.Rewrite("T load<T>(T* ptr) { return ptr[0]; }\nuint a = f(WG * n, K*m);\n", isPrelude: false);
        Assert.Contains("T load<T>(T* ptr)", s, StringComparison.Ordinal);
        Assert.Contains("uint a = f(WG * n, K*m);", s, StringComparison.Ordinal);
    }

    [Fact]
    public void ATypeAliasOfAnElementTypeNamesItsPointerElement()
    {
        // state16.slang's STATE_T: not a macro, so SL_PTR_ELEM(STATE_T) resolves through the added alias.
        string s = WgslSourceRewriter.Rewrite("typealias STATE_T = uint16_t;\n", isPrelude: false);
        Assert.Contains("typealias STATE_T = uint; typealias SL_PE_STATE_T = SlU16;", s, StringComparison.Ordinal);
    }

    [Fact]
    public void SixtyFourBitPointersAreEmulated()
    {
        // A Gather with int64 indices (#2179): int64_t* elements load / store int values, uint64_t* (8-byte raw copies) both words.
        string s = WgslSourceRewriter.Rewrite(
            "struct Params { float* in0; int64_t* in1; uint64_t* out0; uint n; };\nint ii = int(p.in1[(d1)]);\nint64_t* q = (int64_t*)p.out0;\n",
            isPrelude: false);
        Assert.Contains("struct Params { SlPtr<float> in0; SlPtr<SlI64> in1; SlPtr<SlU64> out0; uint n; };", s, StringComparison.Ordinal);
        Assert.Contains("int ii = int(p.in1[(d1)]);", s, StringComparison.Ordinal);
        Assert.Contains("SlPtr<SlI64> q = SlPtr<SlI64>(p.out0);", s, StringComparison.Ordinal);
    }

    [Fact]
    public void SixtyFourBitConversionsKeepTheSlotOfAPointer()
    {
        // #2482: `uint64_t(x)` becomes wgsl_ptr.slang's sl_u64 (an SlAddr of a pointer, uint of a number); casts of the address take
        // the SlAddr, and the `uint64_t` type and C-style casts stay 32-bit integers.
        string s = WgslSourceRewriter.Rewrite(
            "uint w = *(uint*)(uint64_t(p.y) + Y_RS + uint64_t(row) * 4);\naddr_t yr = uint64_t (p.y);\nuint64_t n = (uint64_t)row * K;\n",
            isPrelude: false);
        Assert.Contains("uint w = (SlPtr<uint>((sl_u64(p.y) + Y_RS + sl_u64(row) * 4)))[0];", s, StringComparison.Ordinal);
        Assert.Contains("addr_t yr = sl_u64(p.y);", s, StringComparison.Ordinal);
        Assert.Contains("uint n = (uint)row * K;", s, StringComparison.Ordinal);
        Assert.DoesNotContain("uint64_t", s, StringComparison.Ordinal);
    }
}
