using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.WebGpu.Tests;

/// <summary>
/// Models compile to WGSL without a GPU (<see cref="WebGpuProfileDevice"/>): the shared lowering with the WGSL target, the pointer
/// rewrite of <see cref="WgslSourceRewriter"/> and Slang's WGSL back end give WGSL source per kernel.
/// </summary>
public sealed class WebGpuCodeTests
{
    internal static DeviceProfile Profile(int subgroupSize = 32, int slots = 15, bool f16 = false, bool logical = false) => new()
    {
        Provider = "webgpu",
        Name = "WebGPU test profile",
        CodeTarget = WebGpuCodeGenerator.CodeTargetOf(subgroupSize, logical, slots),
        SubgroupSize = subgroupSize,
        MaxSharedMemory = 32768,
        Features = [.. subgroupSize > 1 ? new[] { DeviceFeatures.SubgroupOps } : [], .. f16 ? new[] { DeviceFeatures.Float16 } : []],
        Properties = new Dictionary<string, string> { ["max_workgroup_invocations"] = "1024" },
    };

    public static TheoryData<string> Graphs => ["block", "attention", "experts", "conv", "sample", "int64"];

    // Native subgroups of 32 lanes, logical ones of 8 / 16 lanes (varying hardware sizes) and none (#2131).
    public static TheoryData<string, string> GraphsAndSubgroups => new MatrixTheoryData<string, string>(["block", "attention", "experts", "conv", "sample", "int64"], ["32", "8v", "16v", "1"]);

    [Theory]
    [MemberData(nameof(GraphsAndSubgroups))]
    public void ProfileDeviceCompilesEveryKernelOfAGraph(string graph, string subgroups)
    {
        bool logical = subgroups.EndsWith('v');
        int size = int.Parse(subgroups.TrimEnd('v'), System.Globalization.CultureInfo.InvariantCulture);
        using var device = new WebGpuProfileDevice(Profile(size, logical: logical), new DeviceOptions());
        var artifacts = new CompilationArtifacts();
        var (g, reduced) = Build(graph);
        using var model = CompiledModel.Compile(g, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts.For, MatrixPrecision = reduced ? MatrixPrecision.Reduced : MatrixPrecision.Strict },
            DeviceReserveBytes = 0,
        });
        var portable = artifacts.PortableCodeFor(device);
        Assert.NotEmpty(portable.Entries);
        Assert.All(portable.Entries.Values, code => Assert.Contains("@compute", System.Text.Encoding.UTF8.GetString(code.Span), StringComparison.Ordinal));
        if (size == 1)
        {
            // Without subgroups no kernel may call a subgroup builtin.
            Assert.All(portable.Entries.Values, code => Assert.DoesNotContain("subgroup", System.Text.Encoding.UTF8.GetString(code.Span), StringComparison.Ordinal));
        }

        if (graph is "attention" or "experts" or "sample")
        {
            // The attention's key range, the grouped GEMM's routed tile count and the sampler's reductions guard barriers: they reach WGSL through
            // workgroupUniformLoad (SL_UNIFORM), or Tint's uniformity analysis rejects the barriers (#2146).
            Assert.Contains(portable.Entries.Values, code => System.Text.Encoding.UTF8.GetString(code.Span).Contains("workgroupUniformLoad(", StringComparison.Ordinal));
        }

        // WGSL has no 64-bit integers or storage pointers: int64_t* / uint64_t* parameters are emulated pointers too (#2179), never a `ptr<`
        // type Slang leaves without an address space.
        Assert.All(portable.Entries.Values, code => Assert.DoesNotContain("ptr<,", System.Text.Encoding.UTF8.GetString(code.Span), StringComparison.Ordinal));
        if (graph == "int64")
        {
            // NonZero over int64 / f64 (#2184): the element's two words masked and tested, no 64-bit integer type (WGSL has none).
            var nonzero = portable.Entries.Values.Select(code => System.Text.Encoding.UTF8.GetString(code.Span)).Where(s => s.Contains("fn nonzero(", StringComparison.Ordinal)).ToList();
            Assert.Equal(2, nonzero.Count);
            Assert.All(nonzero, s => Assert.DoesNotMatch(@"\b[iu]64\b", s));
            Assert.Contains(nonzero, s => s.Contains("2147483647", StringComparison.Ordinal) || s.Contains("7fffffff", StringComparison.OrdinalIgnoreCase));
        }
    }

    [Theory]
    [InlineData(32, false, 15, "wgsl_sg32_s15")]
    [InlineData(8, true, 7, "wgsl_sg8v_s7")]
    [InlineData(1, false, 15, "wgsl_sg1_s15")]
    public void CodeTargetsRoundTrip(int size, bool logical, int slots, string expected)
    {
        Assert.Equal(expected, WebGpuCodeGenerator.CodeTargetOf(size, logical, slots));
        Assert.True(WebGpuCodeGenerator.TryParseCodeTarget(expected, out int s, out bool l, out int n));
        Assert.Equal((size, logical, slots), (s, l, n));
    }

    [Theory]
    [InlineData("wgsl_sg1v_s15")]
    [InlineData("wgsl_sg12_s15")]
    [InlineData("wgsl_sg256_s15")]
    [InlineData("wgsl_sg32_s0")]
    public void MalformedCodeTargetsAreRejected(string target)
        => Assert.False(WebGpuCodeGenerator.TryParseCodeTarget(target, out _, out _, out _));

    /// <summary>
    /// Tint (Chrome / Edge) evaluates <c>bitcast&lt;f32&gt;(u32(0x7FC00000))</c> as a constant expression and rejects it ("value nan cannot
    /// be represented as 'f32'", likewise the infinities; naga accepts them): Pow's NaN (pow_onnx, a negative base with a fractional
    /// exponent) reaches WGSL as the bitcast of a function parameter (SL_NAN) and its infinity through Slang's helper (#2176).
    /// </summary>
    [Fact]
    public void NonFiniteConstantsAreNoConstantExpressionsInWgsl()
    {
        using var device = new WebGpuProfileDevice(Profile(), new DeviceOptions());
        var artifacts = new CompilationArtifacts();
        using var model = CompiledModel.Compile(BuildPow(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts.For },
            DeviceReserveBytes = 0,
        });
        var sources = artifacts.PortableCodeFor(device).Entries.Values.Select(code => System.Text.Encoding.UTF8.GetString(code.Span)).ToList();
        Assert.Contains(sources, s => s.Contains("pow_onnx", StringComparison.Ordinal) && s.Contains("sl_float_bits", StringComparison.Ordinal));
        foreach (var bits in new[] { 0x7FC00000u, 0x7F800000u, 0xFF800000u, 0xFFC00000u })
        {
            // The forms Slang writes an asfloat(<constant>) in: decimal and hexadecimal.
            Assert.All(sources, s => Assert.DoesNotContain($"bitcast<f32>(u32({bits}", s, StringComparison.Ordinal));
            Assert.All(sources, s => Assert.DoesNotContain($"bitcast<f32>(u32(0x{bits:x}", s, StringComparison.OrdinalIgnoreCase));
        }
    }

    /// <summary>
    /// f16 caches (#2290): <c>rope_row</c> (rope into the key cache) and <c>cache_write</c> (value cache) store whole 32-bit words, so
    /// their WGSL has no narrow store (<c>atomicAnd</c> + <c>atomicOr</c> on the word) and gets plain, L1-cached access
    /// (<see cref="WgslSlotSpecialization.PlainAccess"/>).
    /// </summary>
    [Theory]
    [InlineData("neox")]
    [InlineData("gptj")]
    public void F16CacheWritesGetPlainAccess(string style)
    {
        const int Heads = 2;
        const int HeadSize = 64;
        var tg = new TG("wgsl-f16-cache");
        var q = tg.InF("q", TG.T, 2 * Heads, HeadSize);
        var k = tg.InF("k", TG.T, Heads, HeadSize);
        var v = tg.InF("v", TG.T, Heads, HeadSize);
        var pos = tg.In("pos", DataType.I32, TG.T, 1);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Heads, HeadSize);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Heads, HeadSize);
        var rope = Attributes.From(("dims", HeadSize), ("base", 10000f), ("style", style));
        tg.B.CacheWrite(kc, tg.B.Emit1("Rope", [k, pos], rope));
        tg.B.CacheWrite(vc, v);
        tg.B.Output("o", tg.B.CachedAttention(tg.B.Emit1("Rope", [q, pos], rope), kc, vc, 0.125f));

        using var device = new WebGpuProfileDevice(Profile(), new DeviceOptions());
        var artifacts = new CompilationArtifacts();
        using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts.For },
            DeviceReserveBytes = 0,
        });
        var sources = artifacts.PortableCodeFor(device).Entries.Values.Select(code => System.Text.Encoding.UTF8.GetString(code.Span)).ToList();
        foreach (string entry in new[] { "fn rope_row(", "fn cache_write(" })
        {
            string wgsl = Assert.Single(sources, s => s.Contains(entry, StringComparison.Ordinal));
            Assert.DoesNotContain("atomicAnd", wgsl, StringComparison.Ordinal);
            WgslSlotSpecialization.PlainAccess(WebGpuKernelSource.Parse(wgsl, standardSubgroups: true).Wgsl, out bool plain);
            Assert.True(plain, entry);
        }
    }

    private static ComputeGraph BuildPow()
    {
        var tg = new TG("wgsl-pow");
        tg.B.Output("y", tg.B.Emit1("Pow", [tg.InF("a", TG.T, 64), tg.InF("b", TG.T, 64)]));
        return tg.B.Build();
    }

    internal static (ComputeGraph Graph, bool Reduced) Build(string name) => name switch
    {
        "block" => (BuildBlock(), false),
        "attention" => (BuildAttention(), true),
        "experts" => (BuildExperts(), false),
        "conv" => (BuildConvolution(), true),
        "sample" => (BuildSampling(), false),
        "int64" => (BuildInt64(), false),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static ComputeGraph BuildInt64()
    {
        // int64 tensors (#2179): a Gather with int64 indices (an int64_t* input), int64 results of casts and Where (int64_t* outputs) and
        // bit-exact 8-byte copies of concatenations (uint64_t* pointers).
        var tg = new TG("wgsl-int64");
        var x = tg.InF("x", TG.T, 7);
        var idx = tg.In("idx", DataType.I64, 4);
        tg.B.Output("gather", tg.B.Emit1("GatherAxis", [x, idx], Attributes.From(("axis", 1L))));
        var ids = tg.In("ids", DataType.I64, TG.T, 6);
        var narrow = tg.B.Emit1("Cast", [ids], Attributes.From(("type", "i32")));
        tg.B.Output("wide", tg.B.Emit1("Cast", [narrow], Attributes.From(("type", "i64"))));
        tg.B.Output("cat", tg.B.Concat(1, tg.B.Slice(ids, 1, 1, 4), tg.B.Slice(ids, 1, 0, 2)));
        var cond = tg.B.Binary("Greater", tg.B.Emit1("Cast", [ids], Attributes.From(("type", "f32"))), tg.Const("zero", [0f], 1));
        tg.B.Output("where", tg.B.Emit1("Where", [cond, ids, tg.B.Emit1("Cast", [tg.B.Slice(x, 1, 0, 6)], Attributes.From(("type", "i64")))]));
        // NonZero over 8-byte elements (#2184): nonzero.slang reads them as their two words (SlU64) and tests each.
        tg.B.Output("nonzero", NonZero(tg, tg.In("mask", DataType.I64, 5, 8)));
        tg.B.Output("nonzero_f64", NonZero(tg, tg.In("values", DataType.F64, 40)));
        return tg.B.Build();
    }

    private static Value NonZero(TG tg, Value x)
    {
        string count = tg.B.DynamicSymbol("nonzero", x.Shape.Dims.Aggregate((Dim)1, (a, b) => a * b));
        return tg.B.Emit1("NonZero", [x], Attributes.From(("count_symbol", count)));
    }

    private static ComputeGraph BuildSampling()
    {
        // The device sampler (sample.slang), compiled at run time by the browser's generator rather than into the package (#2146).
        var tg = new TG("wgsl-sample");
        var logits = tg.InF("logits", TG.T, 1000);
        var parameters = tg.B.Input("params", InputRole.SamplingParameters, DataType.I32, new Shape(TG.T, Dim.Of(SamplingRow.Width)));
        var outs = tg.B.Emit(StandardOps.Sample, [logits, parameters]);
        tg.B.Output("tokens", outs[0]);
        tg.B.Output("logprobs", outs[1]);
        return tg.B.Build();
    }

    private static ComputeGraph BuildConvolution()
    {
        var tg = new TG("wgsl-conv");
        var x = tg.InF("x", Dim.Of(1), 64, 32, 32);
        var attributes = Attributes.From(("strides", new long[] { 1, 1 }), ("pads", new long[] { 1, 1, 1, 1 }), ("dilations", new long[] { 1, 1 }), ("groups", 1L));
        tg.B.Output("y", tg.B.Emit1("Conv", [x, tg.RandW("w", DataType.F16, 0.1f, 128, 64, 3, 3)], attributes));
        return tg.B.Build();
    }

    private static ComputeGraph BuildExperts()
    {
        var tg = new TG("wgsl-experts");
        var x = tg.InF("x", TG.T, 256);
        var ids = tg.In("ids", DataType.I32, TG.T, 2);
        tg.B.Output("y", tg.B.Emit1("MatMulId", [x, tg.RandW("experts", DataType.Q4_K, 0.3f, 8, 128, 256), ids]));
        return tg.B.Build();
    }

    private static ComputeGraph BuildAttention()
    {
        const int Heads = 4;
        const int HeadSize = 64;
        var tg = new TG("wgsl-attention");
        var q = tg.InF("q", TG.T, Heads, HeadSize);
        var k = tg.InF("k", Dim.Of(64), Heads, HeadSize);
        var v = tg.InF("v", Dim.Of(64), Heads, HeadSize);
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v], Attributes.From(("scale", 0.125f))));
        return tg.B.Build();
    }

    private static ComputeGraph BuildBlock()
    {
        const int Hidden = 256;
        const int Ffn = 512;
        var tg = new TG("wgsl-block");
        var x = tg.InF("x", TG.T, Hidden);
        var norm = tg.B.Emit1("RmsNorm", [x, tg.RandW("norm", DataType.F32, 1f, Hidden)], Attributes.From(("eps", 1e-6f)));
        var gate = tg.B.MatMul(norm, tg.RandW("gate", DataType.Q4_K, 0.3f, Ffn, Hidden));
        var up = tg.B.MatMul(norm, tg.RandW("up", DataType.F16, 0.3f, Ffn, Hidden));
        var hidden = tg.B.Mul(tg.B.Silu(gate), up);
        var down = tg.B.MatMul(hidden, tg.RandW("down", DataType.Q6_K, 0.3f, Hidden, Ffn));
        var mixed = tg.B.MatMul(tg.B.Add(down, x), tg.RandW("out", DataType.Q8_0, 0.3f, Hidden, Hidden));
        tg.B.Output("y", tg.B.Emit1("Softmax", [mixed], Attributes.From(("scale", 1f))));
        tg.B.Output("g", tg.B.Unary("Gelu", mixed));
        return tg.B.Build();
    }
}
