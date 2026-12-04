using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Metal.Tests;

/// <summary>
/// The implicit-GEMM convolution's tensor-op form (<c>conv_cm</c> <c>CONV_TM</c>, #1139): Metal 4 matmul2d products per K step and a
/// store by each element's tile coordinates, against the 8x8 simdgroup-matrix form (<c>CONV_FRAG8</c>) on the same device.
/// </summary>
public sealed class TensorOpsConvolutionTests
{
    /// <summary>
    /// Reduced precision (f16 products, PARTS 1), strict (split f16, three products per step, PARTS 4) and fast precision (scaled hi
    /// parts, HI_ONLY) on 128- and 64-channel tiles: channel counts and pixel counts that leave partial tiles, a reduction length that is
    /// no multiple of the 32-value K step, a bias, two images and K splits (the 6 x 7 map).
    /// </summary>
    [Theory]
    [InlineData(MatrixPrecision.Reduced, 136, 23, 29)]
    [InlineData(MatrixPrecision.Reduced, 48, 6, 7)]
    [InlineData(MatrixPrecision.Strict, 136, 23, 29)]
    [InlineData(MatrixPrecision.Strict, 48, 6, 7)]
    [InlineData(MatrixPrecision.Fast, 136, 23, 29)]
    [InlineData(MatrixPrecision.Fast, 48, 6, 7)]
    public void TensorOpsConvolutionMatchesTheSimdgroupMatrixForm(MatrixPrecision precision, int outputs, int height, int width)
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.MatrixTensorOps), "The device has no Metal 4 tensor operations on matrix units.");

        var simdgroup = new DeviceOptions();
        simdgroup.DisabledFeatures.Add(DeviceFeatures.MatrixTensorOps);
        var expected = RunConvolution(provider.OpenDevice(info, simdgroup), precision, outputs, height, width, out var expectedSources);
        var actual = RunConvolution(provider.OpenDevice(info), precision, outputs, height, width, out var actualSources);

        Assert.Contains(expectedSources, source => source.Contains("conv_cm", StringComparison.Ordinal) && !MetalTensorOps.Uses(source));
        Assert.Contains(actualSources, source => source.Contains("conv_cm", StringComparison.Ordinal) && MetalTensorOps.Uses(source));
        Assert.Equal(expected.Length, actual.Length);
        double scale = Math.Sqrt(expected.Average(v => (double)v * v));
        Assert.True(scale > 0.1, $"rms {scale}");
        // Reduced and fast precision multiply the same f16 values in both forms (only the summation order differs); the strict forms
        // are both f32-accurate.
        double tolerance = precision == MatrixPrecision.Strict ? 2e-5 : 2e-3;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * scale, $"y[{i}]: {actual[i]} vs {expected[i]} (rms {scale})");
        }
    }

    /// <summary>
    /// A 3x3 convolution (padding 1, bias) of 2 images of 40 channels to <paramref name="outputs"/> channels over a
    /// <paramref name="height"/> x <paramref name="width"/> map, f16 weights under reduced precision, f32 (split on the host) otherwise.
    /// </summary>
    private static float[] RunConvolution(IComputeDevice device, MatrixPrecision precision, int outputs, int height, int width, out List<string> sources)
    {
        using (device)
        {
            const int Images = 2;
            const int Channels = 40;
            var tg = new TG("metal-conv-tm");
            var x = tg.InF("x", Dim.Of(Images), Channels, height, width);
            var weightType = precision == MatrixPrecision.Reduced ? DataType.F16 : DataType.F32;
            var attributes = Attributes.From(("strides", new long[] { 1, 1 }), ("pads", new long[] { 1, 1, 1, 1 }), ("dilations", new long[] { 1, 1 }), ("groups", 1L));
            var conv = tg.B.Emit1("Conv", [x, tg.RandW("w", weightType, 0.1f, outputs, Channels, 3, 3), tg.RandW("b", DataType.F32, 0.5f, outputs)], attributes);
            tg.B.Output("y", conv);
            var graph = tg.B.Build();
            var compiled = new System.Collections.Concurrent.ConcurrentBag<string>();
            ((MetalDevice)device).InvalidSourceFor = kernel =>
            {
                compiled.Add(System.Text.Encoding.UTF8.GetString(kernel.Code));
                return false;
            };
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, MatrixPrecision = precision },
                DeviceReserveBytes = 0,
            });
            var data = new float[Images * Channels * height * width];
            for (int i = 0; i < data.Length; i++)
            {
                // Magnitudes from 2^-12 to 2^12 by input row: the taps of one 16-pixel block read rows of different ranges, so the split
                // forms' blocks change scale between K steps (by more than the 2^12 a carried scale keeps).
                int row = i / width % height;
                data[i] = MathF.Sin(i * 0.37f) * MathF.ScaleB(1f, 6 * (row % 5) - 12);
            }

            model.SetInput(graph.Inputs[0], System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
            model.Run(new RunParameters());
            var values = new float[Images * outputs * height * width];
            model.GetOutput<float>("y", values);
            sources = [.. compiled];
            return values;
        }
    }
}
