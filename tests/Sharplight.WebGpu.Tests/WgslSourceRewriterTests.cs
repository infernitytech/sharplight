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
    public void NullptrBecomesTheNullPointer()
    {
        Assert.Contains("f(SlNull(), 3)", WgslSourceRewriter.Rewrite("f(nullptr, 3);\n", isPrelude: false), StringComparison.Ordinal);
    }
}
