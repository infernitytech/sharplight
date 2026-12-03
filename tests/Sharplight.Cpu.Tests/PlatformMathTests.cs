using System.Runtime.Intrinsics;
using System.Text.RegularExpressions;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// The scalar exp / tanh of the CPU kernels (#1019): a NativeAOT build takes <c>MathF.Exp</c> / <c>MathF.Tanh</c> from the C library's
/// libm, and termux-docker's bionic rounds about a tenth of <c>expf</c>'s inputs 1 ulp away from glibc's, enough to move greedy ids at the
/// x64 <c>v128</c> tier (whose softmax and SiLU run scalar). The kernels use <see cref="VectorExp.Exp(float)"/> and
/// <see cref="VectorActivations.Tanh(float)"/> instead.
/// </summary>
public sealed class PlatformMathTests
{
    [Fact]
    public void ScalarExpIsTheVectorLaneAndWithinTwoUlp()
    {
        var rnd = new Random(1019);
        var inputs = new List<float> { 0f, -0f, 1f, -1f, -87.3f, 88.7f, 1e-8f, -1e-8f };
        for (int i = 0; i < 50_000; i++)
        {
            inputs.Add((float)Math.Min(88.72, (rnd.NextDouble() * 176) - 87.3));
        }

        foreach (float x in inputs)
        {
            float actual = VectorExp.Exp(x);
            Assert.Equal(BitConverter.SingleToUInt32Bits(VectorExp.Exp(Vector128.Create(x)).ToScalar()), BitConverter.SingleToUInt32Bits(actual));
            float expected = (float)Math.Exp(x);
            float ulp = MathF.BitIncrement(expected) - expected;
            Assert.True(Math.Abs(actual - expected) <= 2 * ulp, $"exp({x}) = {actual}, expected {expected}");
        }
    }

    [Fact]
    public void ScalarExpEdges()
    {
        Assert.Equal(0f, VectorExp.Exp(float.NegativeInfinity));
        Assert.Equal(0f, VectorExp.Exp(-200f));
        Assert.Equal(float.PositiveInfinity, VectorExp.Exp(200f));
        Assert.Equal(float.PositiveInfinity, VectorExp.Exp(float.PositiveInfinity));
        Assert.True(float.IsNaN(VectorExp.Exp(float.NaN)));
        Assert.Equal(1f, VectorExp.Exp(0f));
    }

    [Fact]
    public void ScalarTanhIsAccurateAndOdd()
    {
        var rnd = new Random(19);
        var inputs = new List<float> { 0f, 0.5f, 0.625f, 0.62499994f, 1f, 9f, 20f, 100f, 1e-6f, 1e-30f };
        for (int i = 0; i < 50_000; i++)
        {
            inputs.Add((float)((rnd.NextDouble() * 20) - 10));
        }

        foreach (float x in inputs)
        {
            float actual = VectorActivations.Tanh(x);
            double expected = Math.Tanh(x);
            Assert.True(Math.Abs(actual - expected) <= Math.Max(4e-7 * Math.Abs(expected), 1e-38), $"tanh({x}) = {actual}, expected {expected}");
            Assert.Equal(BitConverter.SingleToUInt32Bits(-actual), BitConverter.SingleToUInt32Bits(VectorActivations.Tanh(-x)));
        }

        Assert.Equal(1f, VectorActivations.Tanh(float.PositiveInfinity));
        Assert.Equal(-1f, VectorActivations.Tanh(float.NegativeInfinity));
        Assert.True(float.IsNaN(VectorActivations.Tanh(float.NaN)));
        Assert.True(float.IsNegative(VectorActivations.Tanh(-0f)));
    }

    /// <summary>The scalar tanh equals the four-lane form wherever the vector form's multiply-adds are fused the same way (FMA3 / NEON).</summary>
    [Fact]
    public void ScalarTanhIsTheVectorLaneWithHardwareFma()
    {
        if (!System.Runtime.Intrinsics.X86.Fma.IsSupported && !System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported)
        {
            return;
        }

        var rnd = new Random(23);
        for (int i = 0; i < 20_000; i++)
        {
            float x = (float)((rnd.NextDouble() * 20) - 10);
            Assert.Equal(BitConverter.SingleToUInt32Bits(VectorActivations.Tanh(Vector128.Create(x)).ToScalar()), BitConverter.SingleToUInt32Bits(VectorActivations.Tanh(x)));
        }
    }

    /// <summary>
    /// No CPU kernel calls libm's float exp / tanh: a new one would make NativeAOT builds on different C libraries part again (#1019).
    /// The host-side sampling reference is exempt.
    /// </summary>
    [Fact]
    public void CpuKernelsDoNotCallLibmExpOrTanh()
    {
        string dir = Path.Combine(RepositoryRoot(), "src", "Sharplight.Cpu");
        var pattern = new Regex(@"\bMathF\.(Exp|Tanh)\(");
        var offenders = new List<string>();
        foreach (string file in Directory.EnumerateFiles(dir, "*.cs", SearchOption.AllDirectories))
        {
            string name = Path.GetFileName(file);
            if (name == "SamplingReference.cs" || file.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}") || file.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}"))
            {
                continue;
            }

            string[] lines = File.ReadAllLines(file);
            for (int i = 0; i < lines.Length; i++)
            {
                string code = lines[i].TrimStart();
                if (!code.StartsWith("//", StringComparison.Ordinal) && pattern.IsMatch(code))
                {
                    offenders.Add($"{Path.GetRelativePath(dir, file)}:{i + 1}: {code}");
                }
            }
        }

        Assert.True(offenders.Count == 0, "Use VectorExp.Exp(float) / VectorActivations.Tanh(float) instead of:\n" + string.Join("\n", offenders));
    }

    // From the test assembly's output directory, not [CallerFilePath]: deterministic CI builds
    // (ContinuousIntegrationBuild=true) map source paths to /_/, so the source path has no root above it.
    private static string RepositoryRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !File.Exists(Path.Combine(dir.FullName, "Sharplight.slnx")))
        {
            dir = dir.Parent;
        }

        return dir?.FullName ?? throw new InvalidOperationException("repository root not found");
    }
}
