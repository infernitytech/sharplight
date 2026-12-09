using System.Runtime.InteropServices;
using Sharplight.WebGpu.Interop;

namespace Sharplight.WebGpu.Tests;

/// <summary>
/// Runs the interop layer against a real WebGPU implementation. The library comes from <c>SHARPLIGHT_WEBGPU_LIBRARY</c>; the tests
/// skip when there is no library or no adapter. Mesa's lavapipe serves as the adapter on machines without a GPU.
/// </summary>
public sealed class WebGpuInteropTests
{
    private const string ScaleShader = """
        struct Params { k: f32, n: u32 }
        @group(0) @binding(0) var<storage, read> params: Params;
        @group(0) @binding(1) var<storage, read_write> x: array<f32>;
        @group(0) @binding(2) var<storage, read_write> y: array<f32>;

        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x < params.n) {
                y[id.x] = x[id.x] * 2.0 + params.k;
            }
        }
        """;

    [Fact]
    public void ComputeShaderRunsAndReadsBack()
    {
        using WebGpuContext context = CreateContextOrSkip();
        const int count = 1000;
        float[] input = new float[count];
        for (int i = 0; i < count; i++)
        {
            input[i] = i * 0.5f;
        }

        const WgpuBufferUsage storage = WgpuBufferUsage.Storage | WgpuBufferUsage.CopyDst | WgpuBufferUsage.CopySrc;
        nint parameters = context.CreateBuffer(8, storage);
        nint x = context.CreateBuffer(count * 4, storage);
        nint y = context.CreateBuffer(count * 4, storage);
        context.WriteBuffer(parameters, 0, [.. BitConverter.GetBytes(3.0f), .. BitConverter.GetBytes((uint)count)]);
        context.WriteBuffer(x, 0, MemoryMarshal.AsBytes<float>(input));

        (nint pipeline, nint layout) = context.CreateComputePipeline(ScaleShader, "main", 2);
        nint group = context.CreateBindGroup(layout,
        [
            new WebGpuBinding(0, parameters, 0, 8),
            new WebGpuBinding(1, x, 0, count * 4),
            new WebGpuBinding(2, y, 0, count * 4),
        ]);
        context.Dispatch(pipeline, group, (count + 63) / 64, 1, 1);
        context.Synchronize();

        float[] output = new float[count];
        context.ReadBuffer(y, 0, MemoryMarshal.AsBytes<float>(output));
        for (int i = 0; i < count; i++)
        {
            Assert.Equal((input[i] * 2f) + 3f, output[i]);
        }

        context.ReleaseBindGroup(group);
        context.ReleaseBindGroupLayout(layout);
        context.ReleasePipeline(pipeline);
        context.ReleaseBuffer(parameters);
        context.ReleaseBuffer(x);
        context.ReleaseBuffer(y);
    }

    [Fact]
    public void CopyAndClearWorkInOneBatch()
    {
        using WebGpuContext context = CreateContextOrSkip();
        const WgpuBufferUsage usage = WgpuBufferUsage.CopyDst | WgpuBufferUsage.CopySrc;
        nint source = context.CreateBuffer(16, usage);
        nint target = context.CreateBuffer(16, usage);
        context.WriteBuffer(source, 0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        context.WriteBuffer(target, 0, [9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9]);
        context.CopyBuffer(source, 4, target, 0, 8);
        context.ClearBuffer(target, 12, 4);

        byte[] result = new byte[16];
        context.ReadBuffer(target, 0, result);

        Assert.Equal(new byte[] { 5, 6, 7, 8, 9, 10, 11, 12, 9, 9, 9, 9, 0, 0, 0, 0 }, result);
        context.ReleaseBuffer(source);
        context.ReleaseBuffer(target);
    }

    [Fact]
    public void CopiesSubmittedWithTheWorkAreReadWithoutAnotherSubmission()
    {
        // #2475: a segment copies the ranges it will read into a read-back buffer in its last piece and maps that buffer afterwards.
        using WebGpuContext context = CreateContextOrSkip();
        nint source = context.CreateBuffer(16, WgpuBufferUsage.CopyDst | WgpuBufferUsage.CopySrc);
        nint readBack = context.CreateBuffer(512, WgpuBufferUsage.MapRead | WgpuBufferUsage.CopyDst);
        context.WriteBuffer(source, 0, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        context.CopyBuffer(source, 0, readBack, 0, 8);
        context.CopyBuffer(source, 8, readBack, 256, 8);
        long epoch = context.WorkEpoch;
        context.Flush();

        byte[] first = new byte[8], second = new byte[8], again = new byte[16];
        context.ReadMapped(readBack, 256, second);
        context.ReadMapped(readBack, 0, first);
        context.ReadBuffer(source, 0, again);

        Assert.Equal(new byte[] { 1, 2, 3, 4, 5, 6, 7, 8 }, first);
        Assert.Equal(new byte[] { 9, 10, 11, 12, 13, 14, 15, 16 }, second);
        Assert.Equal(epoch, context.WorkEpoch);
        context.ClearBuffer(source, 0, 4);
        Assert.True(context.WorkEpoch > epoch, "a clear changes a buffer: copies made before it are stale");
        context.ReleaseBuffer(source);
        context.ReleaseBuffer(readBack);
    }

    [Fact]
    public void BrokenShaderReportsCompilerMessage()
    {
        using WebGpuContext context = CreateContextOrSkip();

        WebGpuException exception = Assert.Throws<WebGpuException>(
            () => context.CreateComputePipeline("@compute @workgroup_size(1) fn main() { let a: f32 = undefined_symbol; }", "main", 1));

        TestContext.Current.SendDiagnosticMessage(exception.Message);
        Assert.Contains("undefined_symbol", exception.Message, StringComparison.Ordinal);

        // The context stays usable after a failed compilation.
        (nint pipeline, nint layout) = context.CreateComputePipeline(ScaleShader, "main", 2);
        context.ReleaseBindGroupLayout(layout);
        context.ReleasePipeline(pipeline);
    }

    [Fact]
    public void ReportsAdapterInfoAndLimits()
    {
        using WebGpuContext context = CreateContextOrSkip();

        TestContext.Current.SendDiagnosticMessage($"Adapter: {context.AdapterInfo} f16={context.HasF16} subgroups={context.HasSubgroups}");
        TestContext.Current.SendDiagnosticMessage($"Limits: storage={context.Limits.MaxStorageBufferBindingSize} buffer={context.Limits.MaxBufferSize} buffers/stage={context.Limits.MaxStorageBuffersPerShaderStage} wgStorage={context.Limits.MaxComputeWorkgroupStorageSize} invocations={context.Limits.MaxComputeInvocationsPerWorkgroup} size={context.Limits.MaxComputeWorkgroupSizeX}/{context.Limits.MaxComputeWorkgroupSizeY}/{context.Limits.MaxComputeWorkgroupSizeZ} perDim={context.Limits.MaxComputeWorkgroupsPerDimension} bindGroups={context.Limits.MaxBindGroups} bindings={context.Limits.MaxBindingsPerBindGroup} minStorageAlign={context.Limits.MinStorageBufferOffsetAlignment}");
        Assert.NotEqual(WgpuBackendType.Undefined, context.AdapterInfo.BackendType);
        Assert.True(context.Limits.MaxStorageBufferBindingSize >= 128UL * 1024 * 1024);
        Assert.True(context.Limits.MaxStorageBuffersPerShaderStage >= 8);
        Assert.True(context.Limits.MaxComputeInvocationsPerWorkgroup >= 256);
    }

    [Fact]
    public void FallbackAdapterCanBeForced()
    {
        using WebGpuContext context = CreateContextOrSkip(forceFallback: true);

        TestContext.Current.SendDiagnosticMessage($"Fallback adapter: {context.AdapterInfo} f16={context.HasF16} subgroups={context.HasSubgroups} storage={context.Limits.MaxStorageBufferBindingSize} buffers/stage={context.Limits.MaxStorageBuffersPerShaderStage} invocations={context.Limits.MaxComputeInvocationsPerWorkgroup}");
        Assert.Equal(WgpuAdapterType.CPU, context.AdapterInfo.AdapterType);
    }

    [Fact]
    public void SubgroupSizeIsMeasured()
    {
        using WebGpuContext context = CreateContextOrSkip();
        var (min, max) = context.ProbeSubgroupSize();
        TestContext.Current.SendDiagnosticMessage($"Subgroups: {context.HasSubgroups} (standard: {context.StandardSubgroups}), sizes {min}..{max}");
        if (context.HasSubgroups)
        {
            Assert.InRange(min, 1u, 128u);
            Assert.True(max >= min);
        }
    }

    // The fallback (software) adapter by default: the agent machines' GPUs belong to other sessions (Vulkan, and so wgpu, sees all of them).
    // SHARPLIGHT_WEBGPU_TEST_GPU=1 runs on the default adapter.
    internal static bool UseGpu => Sharplight.Runtime.FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_TEST_GPU") == true;

    private static WebGpuContext CreateContextOrSkip(bool? forceFallback = null)
    {
        forceFallback ??= !UseGpu;
        if (!WebGpuContext.TryCreate(forceFallback.Value, out WebGpuContext? context, out string? error))
        {
            Assert.Skip($"No WebGPU device: {error}");
        }

        return context!;
    }
}
