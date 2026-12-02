using System.Diagnostics;
using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// <see cref="SpirvHalfConversions"/> (#746), without a device: a compiler for a device without shaderFloat16 turns Slang's
/// <c>f16tof32</c> / <c>f32tof16</c> into GLSL.std.450 <c>UnpackHalf2x16</c> / <c>PackHalf2x16</c>, so the kernel declares no
/// <c>Float16</c>; f16 arithmetic keeps the capability. The live check is <see cref="AndroidProfileDeviceTests"/> (llvmpipe with fp16
/// disabled, f16 weights and caches against the CPU).
/// </summary>
public sealed class SpirvHalfConversionsTests
{
    private const string Conversions = """
        struct Params { uint* x; float* y; uint* z; uint n; };
        [[vk::push_constant]] ConstantBuffer<Params> p;
        [numthreads(64, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID)
        {
            uint i = tid.x;
            if (i >= p.n) { return; }
            uint w = p.x[i];
            float a = f16tof32(w & 0xFFFFu);
            float b = f16tof32(w >> 16);
            p.y[i] = a * 2.0f + b;
            p.z[i] = f32tof16(a + b) | (f32tof16(a - b) << 16);
        }
        """;

    private const string Arithmetic = """
        struct Params { half* x; half* y; uint n; };
        [[vk::push_constant]] ConstantBuffer<Params> p;
        [numthreads(64, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID)
        {
            uint i = tid.x;
            if (i >= p.n) { return; }
            p.y[i] = p.x[i] * half(2.0) + half(1.0);
        }
        """;

    private static readonly Dictionary<string, string> NoMacros = new(StringComparer.Ordinal);

    [Fact]
    public void ConversionsDeclareNoFloat16()
    {
        var plain = new SlangCompiler().Compile("half_conversions.slang", Conversions, "main", ShaderTarget.SpirV, NoMacros, null, TestContext.Current.CancellationToken);
        var rewritten = new SlangCompiler { SpirvWithoutFloat16 = true }.Compile("half_conversions.slang", Conversions, "main", ShaderTarget.SpirV, NoMacros, null, TestContext.Current.CancellationToken);
        Assert.NotEqual(plain.CacheKey, rewritten.CacheKey);
        Assert.True(SpirvHalfConversions.DeclaresFloat16(plain.Code), "Slang's conversions declare Float16 (else this test checks nothing)");
        Assert.False(SpirvHalfConversions.DeclaresFloat16(rewritten.Code));
        Validate(rewritten.Code);
    }

    [Fact]
    public void ArithmeticKeepsFloat16()
    {
        var plain = new SlangCompiler().Compile("half_arithmetic.slang", Arithmetic, "main", ShaderTarget.SpirV, NoMacros, null, TestContext.Current.CancellationToken);
        Assert.True(SpirvHalfConversions.DeclaresFloat16(plain.Code));
        Assert.Same(plain.Code, SpirvHalfConversions.Rewrite(plain.Code));
    }

    [Fact]
    public void ModulesWithoutHalfAreUnchanged()
    {
        const string source = """
            struct Params { float* y; uint n; };
            [[vk::push_constant]] ConstantBuffer<Params> p;
            [numthreads(64, 1, 1)]
            void main(uint3 tid : SV_DispatchThreadID) { if (tid.x < p.n) { p.y[tid.x] = 256.0f; } }
            """;
        var code = new SlangCompiler().Compile("no_half.slang", source, "main", ShaderTarget.SpirV, NoMacros, null, TestContext.Current.CancellationToken).Code;
        Assert.Same(code, SpirvHalfConversions.Rewrite(code));
    }

    /// <summary>Runs <c>spirv-val</c> on <paramref name="code"/> when it is installed (SPIRV-Tools).</summary>
    private static void Validate(byte[] code)
    {
        string path = Path.Combine(Path.GetTempPath(), $"sharplight-half-{Environment.ProcessId}-{Guid.NewGuid():N}.spv");
        File.WriteAllBytes(path, code);
        try
        {
            Process process;
            try
            {
                process = Process.Start(new ProcessStartInfo("spirv-val", ["--target-env", "vulkan1.3", path])
                {
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                })!;
            }
            catch (System.ComponentModel.Win32Exception)
            {
                return;
            }

            using (process)
            {
                string errors = process.StandardError.ReadToEnd() + process.StandardOutput.ReadToEnd();
                process.WaitForExit();
                Assert.True(process.ExitCode == 0, "spirv-val: " + errors);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }
}
