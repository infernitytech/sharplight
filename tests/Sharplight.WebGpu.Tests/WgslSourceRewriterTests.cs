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
        Assert.Contains("uint a = uint(q) + 8u;", s, StringComparison.Ordinal);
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
}
