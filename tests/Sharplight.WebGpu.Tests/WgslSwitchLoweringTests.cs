namespace Sharplight.WebGpu.Tests;

/// <summary>
/// <see cref="WgslSwitchLowering"/> (#2147): WGSL switches (the slot dispatch Slang emits for Kernels/wgsl_ptr.slang) become if / else
/// chains, which SwiftShader compiles in seconds where switches in a loop exhausted Chrome's GPU process. Whether the results compile
/// is checked by the kernel suite on the WebGPU provider and by tools/webgpu-browser/check-wgsl.sh (PIPELINES=1).
/// </summary>
public sealed class WgslSwitchLoweringTests
{
    private const string Load = """
        fn sl_wg_load_0( b_1 : u32,  o_1 : u32) -> u32
        {
            var w_0 : u32 = (o_1 >> (u32(2)));
            var r_0 : u32;
            switch(b_1)
            {
            case u32(0):
                {
                    var _S3 : u32 = atomicLoad(&(sl_wg0_0[w_0]));
                    r_0 = _S3;
                }
            case u32(1):
                {
                    var _S4 : u32 = atomicLoad(&(sl_wg1_0[w_0]));
                    r_0 = _S4;
                }
            default :
                {
                    r_0 = u32(0);
                }
            }
            return r_0;
        }
        """;

    [Fact]
    public void SlotSwitchBecomesAnIfChain()
    {
        string wgsl = WgslSwitchLowering.Apply(Load, out int rewritten);

        Assert.Equal(1, rewritten);
        Assert.DoesNotContain("switch", wgsl, StringComparison.Ordinal);
        Assert.DoesNotContain("case", wgsl, StringComparison.Ordinal);
        Assert.Contains("if (b_1 == u32(0))", wgsl, StringComparison.Ordinal);
        Assert.Contains("else if (b_1 == u32(1))", wgsl, StringComparison.Ordinal);
        Assert.Contains("var _S4 : u32 = atomicLoad(&(sl_wg1_0[w_0]));", wgsl, StringComparison.Ordinal);
        Assert.Matches(@"else\s*\{\s*r_0 = u32\(0\);\s*\}", wgsl);
        Assert.EndsWith("return r_0;\n}", wgsl.ReplaceLineEndings("\n"), StringComparison.Ordinal);
    }

    [Fact]
    public void SeveralValuesPerCaseAndNoDefault()
    {
        string wgsl = WgslSwitchLowering.Apply("""
            switch (k) {
              case 1u, 2u: { x = 1u; }
              case 3u { x = 2u; }
            }
            """, out int rewritten);

        Assert.Equal(1, rewritten);
        Assert.Contains("if (k == 1u || k == 2u)", wgsl, StringComparison.Ordinal);
        Assert.Contains("else if (k == 3u)", wgsl, StringComparison.Ordinal);
        Assert.DoesNotContain("else\n", wgsl.ReplaceLineEndings("\n"), StringComparison.Ordinal);
    }

    [Fact]
    public void NestedSwitchesAreRewritten()
    {
        string wgsl = WgslSwitchLowering.Apply("""
            switch(a)
            {
            case u32(0):
                {
                    switch(b)
                    {
                    case u32(0):
                        {
                            y = 1u;
                        }
                    default :
                        {
                        }
                    }
                }
            default :
                {
                }
            }
            """, out int rewritten);

        Assert.Equal(2, rewritten);
        Assert.DoesNotContain("switch", wgsl, StringComparison.Ordinal);
        Assert.Contains("if (b == u32(0))", wgsl, StringComparison.Ordinal);
    }

    [Fact]
    public void SwitchWithABreakOrAnExpressionSelectorStays()
    {
        const string withBreak = """
            loop {
                switch(b)
                {
                case u32(0):
                    {
                        if (x) { break; }
                        y = 1u;
                    }
                default :
                    {
                    }
                }
            }
            """;
        const string expression = """
            switch(f(b))
            {
            case u32(0):
                {
                    y = 1u;
                }
            default :
                {
                }
            }
            """;

        Assert.Equal(withBreak, WgslSwitchLowering.Apply(withBreak, out int a));
        Assert.Equal(expression, WgslSwitchLowering.Apply(expression, out int b));
        Assert.Equal(0, a + b);
    }

    [Fact]
    public void DefaultOnlyKeepsItsBody()
    {
        string wgsl = WgslSwitchLowering.Apply("switch(b)\n{\ndefault :\n    {\n        y = 2u;\n    }\n}\nz = 1u;", out int rewritten);

        Assert.Equal(1, rewritten);
        Assert.Equal("{\n        y = 2u;\n    }\nz = 1u;", wgsl.ReplaceLineEndings("\n"));
    }
}
