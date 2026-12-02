using Sharplight.Metal.Interop;

namespace Sharplight.Metal;

/// <summary>
/// Metal 4 tensor operations (<c>mpp::tensor_ops::matmul2d</c> of MetalPerformancePrimitives), which back
/// <see cref="Sharplight.Runtime.DeviceFeatures.MatrixTensorOps"/>: whether a GPU offers them, and the compile options their kernels need.
/// </summary>
/// <remarks>
/// Every Metal 4 GPU (Apple7 and later on macOS 26) compiles them, but only GPUs with matrix units in their shader cores run them faster
/// than simdgroup matrices: on the Mac mini's M6 (Apple GPU family 10) the 64 x 128 prefill tile runs at 12.8 TFLOPS against gemm_sg's ~4.4
/// (#717), while llama.cpp measured no gain on Apple7-9 and enables its tensor kernels from the M5 / A19 on. So the feature is offered from
/// GPU family 10 on, where Metal 4 is supported and a probe kernel compiles; <c>SHARPLIGHT_MTL_TENSOR_OPS=0</c> turns it off, <c>=1</c>
/// offers it on any Metal 4 GPU whose compiler accepts the probe (for measurements on older GPUs).
/// </remarks>
internal static class MetalTensorOps
{
    /// <summary>The first GPU family (<c>MTLGPUFamilyApple10</c>: M5, M6, A19) with matrix units the tensor operations run on.</summary>
    public const int FirstFamily = 10;

    /// <summary><c>MTLLanguageVersion4_0</c>: the MetalPerformancePrimitives headers are only exposed from this language version on.</summary>
    public const nuint LanguageVersion4 = 4 << 16;

    /// <summary>The header kernels using the tensor operations include; a source naming it is compiled at <see cref="LanguageVersion4"/>.</summary>
    private const string Header = "MetalPerformancePrimitives/MetalPerformancePrimitives.h";

    private const string ProbeSource = """
        #include <metal_stdlib>
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;
        kernel void sl_tensor_probe(device half* a [[buffer(0)]], device half* b [[buffer(1)]], device float* c [[buffer(2)]])
        {
            typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> T;
            auto tA = T(a, dextents<int32_t, 2>(32, 64));
            auto tB = T(b, dextents<int32_t, 2>(32, 128));
            matmul2d<matmul2d_descriptor(64, 128, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<8>> mm;
            auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            for (int i = 0; i < cT.get_capacity(); i++) cT[i] = 0;
            mm.run(tA, tB, cT);
            cT.store(tensor(c, dextents<int32_t, 2>(128, 64)));
        }
        """;

    /// <summary>True when <paramref name="source"/> uses the tensor operations (it must then be compiled at <see cref="LanguageVersion4"/>).</summary>
    public static bool Uses(string source) => source.Contains(Header, StringComparison.Ordinal);

    /// <summary>
    /// Whether a GPU of family <paramref name="appleFamily"/> with <paramref name="metal4"/> gets the feature (before the probe; the
    /// known-family profiles take this alone).
    /// </summary>
    public static bool Offered(int appleFamily, bool metal4) => metal4 && Override switch
    {
        "0" => false,
        "1" => true,
        _ => appleFamily >= FirstFamily,
    };

    /// <summary>Sets the language version a source using the tensor operations needs on <paramref name="options"/> (<c>MTLCompileOptions</c>).</summary>
    public static void Configure(nint options, string source)
    {
        if (Uses(source))
        {
            ObjCRuntime.SendVoidIndex(options, Selectors.SetLanguageVersion, LanguageVersion4);
        }
    }

    /// <summary>Compiles a small tensor-operations kernel into a pipeline on <paramref name="device"/>. The caller holds an autorelease pool.</summary>
    public static unsafe bool Probe(nint device)
    {
        nint options = Foundation.New("MTLCompileOptions");
        nint library = 0, function = 0, pipeline = 0;
        try
        {
            Configure(options, ProbeSource);
            nint error = 0;
            library = ObjCRuntime.Send(device, Selectors.NewLibraryWithSource, Foundation.String(ProbeSource), options, &error);
            if (library == 0)
            {
                return false;
            }

            function = ObjCRuntime.Send(library, Selectors.NewFunctionWithName, Foundation.String("sl_tensor_probe"));
            if (function == 0)
            {
                return false;
            }

            error = 0;
            pipeline = ObjCRuntime.Send(device, Selectors.NewComputePipelineStateWithFunction, function, &error);
            return pipeline != 0;
        }
        finally
        {
            foreach (nint o in new[] { pipeline, function, library, options })
            {
                if (o != 0)
                {
                    Foundation.Release(o);
                }
            }
        }
    }

    private static string? Override => Sharplight.Runtime.FeatureToggles.Read("SHARPLIGHT_MTL_TENSOR_OPS");
}
