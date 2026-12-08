using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>
/// The standard <c>webgpu.h</c> C API (wgpu-native, Dawn, emdawnwebgpu) as far as the provider uses it. Handles are <see cref="nint"/>;
/// <c>WGPUBool</c> is <see cref="uint"/>. <see cref="WebGpuLibrary.EnsureResolver"/> must run before the first call. Asynchronous calls
/// return a <see cref="WgpuFuture"/> that <see cref="wgpuInstanceWaitAny"/> waits for.
/// </summary>
internal static unsafe partial class WgpuApi
{
    /// <summary><c>WGPU_STRLEN</c>: a string view's length for null-terminated strings.</summary>
    public static readonly nuint StringLength = nuint.MaxValue;

    /// <summary><c>WGPU_WHOLE_SIZE</c>.</summary>
    public const ulong WholeSize = ulong.MaxValue;

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial nint wgpuCreateInstance(WgpuInstanceDescriptor* descriptor);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial WgpuFuture wgpuInstanceRequestAdapter(nint instance, WgpuRequestAdapterOptions* options, WgpuRequestAdapterCallbackInfo callbackInfo);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial WgpuWaitStatus wgpuInstanceWaitAny(nint instance, nuint futureCount, WgpuFutureWaitInfo* futures, ulong timeoutNanoseconds);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuInstanceProcessEvents(nint instance);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuInstanceRelease(nint instance);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial WgpuStatus wgpuAdapterGetInfo(nint adapter, WgpuAdapterInfo* info);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuAdapterInfoFreeMembers(WgpuAdapterInfo info);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial WgpuStatus wgpuAdapterGetLimits(nint adapter, WgpuLimits* limits);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial uint wgpuAdapterHasFeature(nint adapter, WgpuFeatureName feature);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial WgpuFuture wgpuAdapterRequestDevice(nint adapter, WgpuDeviceDescriptor* descriptor, WgpuRequestDeviceCallbackInfo callbackInfo);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuAdapterRelease(nint adapter);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial nint wgpuDeviceGetQueue(nint device);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial WgpuStatus wgpuDeviceGetLimits(nint device, WgpuLimits* limits);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial uint wgpuDeviceHasFeature(nint device, WgpuFeatureName feature);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial nint wgpuDeviceCreateBuffer(nint device, WgpuBufferDescriptor* descriptor);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial nint wgpuDeviceCreateShaderModule(nint device, WgpuShaderModuleDescriptor* descriptor);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial nint wgpuDeviceCreateBindGroupLayout(nint device, WgpuBindGroupLayoutDescriptor* descriptor);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial nint wgpuDeviceCreatePipelineLayout(nint device, WgpuPipelineLayoutDescriptor* descriptor);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial nint wgpuDeviceCreateComputePipeline(nint device, WgpuComputePipelineDescriptor* descriptor);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial nint wgpuDeviceCreateBindGroup(nint device, WgpuBindGroupDescriptor* descriptor);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial nint wgpuDeviceCreateCommandEncoder(nint device, WgpuCommandEncoderDescriptor* descriptor);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuDevicePushErrorScope(nint device, WgpuErrorFilter filter);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial WgpuFuture wgpuDevicePopErrorScope(nint device, WgpuPopErrorScopeCallbackInfo callbackInfo);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuDeviceDestroy(nint device);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuDeviceRelease(nint device);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuQueueWriteBuffer(nint queue, nint buffer, ulong bufferOffset, void* data, nuint size);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuQueueSubmit(nint queue, nuint commandCount, nint* commands);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial WgpuFuture wgpuQueueOnSubmittedWorkDone(nint queue, WgpuQueueWorkDoneCallbackInfo callbackInfo);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuQueueRelease(nint queue);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial WgpuFuture wgpuBufferMapAsync(nint buffer, WgpuMapMode mode, nuint offset, nuint size, WgpuBufferMapCallbackInfo callbackInfo);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void* wgpuBufferGetConstMappedRange(nint buffer, nuint offset, nuint size);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void* wgpuBufferGetMappedRange(nint buffer, nuint offset, nuint size);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuBufferUnmap(nint buffer);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuBufferDestroy(nint buffer);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuBufferRelease(nint buffer);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial ulong wgpuBufferGetSize(nint buffer);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial nint wgpuCommandEncoderBeginComputePass(nint commandEncoder, WgpuComputePassDescriptor* descriptor);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuCommandEncoderCopyBufferToBuffer(nint commandEncoder, nint source, ulong sourceOffset, nint destination, ulong destinationOffset, ulong size);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuCommandEncoderClearBuffer(nint commandEncoder, nint buffer, ulong offset, ulong size);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial nint wgpuCommandEncoderFinish(nint commandEncoder, WgpuCommandBufferDescriptor* descriptor);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuCommandEncoderRelease(nint commandEncoder);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuComputePassEncoderSetPipeline(nint computePassEncoder, nint pipeline);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuComputePassEncoderSetBindGroup(nint computePassEncoder, uint groupIndex, nint group, nuint dynamicOffsetCount, uint* dynamicOffsets);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuComputePassEncoderSetImmediates(nint computePassEncoder, uint offset, uint sizeBytes, void* data);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuComputePassEncoderDispatchWorkgroups(nint computePassEncoder, uint workgroupCountX, uint workgroupCountY, uint workgroupCountZ);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial nint wgpuDeviceCreateQuerySet(nint device, WgpuQuerySetDescriptor* descriptor);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuQuerySetRelease(nint querySet);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuCommandEncoderResolveQuerySet(nint commandEncoder, nint querySet, uint firstQuery, uint queryCount, nint destination, ulong destinationOffset);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuComputePassEncoderEnd(nint computePassEncoder);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuComputePassEncoderRelease(nint computePassEncoder);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuCommandBufferRelease(nint commandBuffer);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial WgpuFuture wgpuShaderModuleGetCompilationInfo(nint shaderModule, WgpuCompilationInfoCallbackInfo callbackInfo);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuShaderModuleRelease(nint shaderModule);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuComputePipelineRelease(nint computePipeline);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuBindGroupRelease(nint bindGroup);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuBindGroupLayoutRelease(nint bindGroupLayout);

    [LibraryImport(WebGpuLibrary.Name)]
    public static partial void wgpuPipelineLayoutRelease(nint pipelineLayout);

    /// <summary>wgpu-native extension <c>wgpuDevicePoll</c>: fallback for waiting where timed <c>wgpuInstanceWaitAny</c> is not available.</summary>
    /// <param name="device">The device.</param>
    /// <param name="wait">True to block until the queue is idle.</param>
    /// <param name="submissionIndex">Null for the last submission.</param>
    /// <returns>True when the queue is empty.</returns>
    [LibraryImport(WebGpuLibrary.Name)]
    public static partial uint wgpuDevicePoll(nint device, uint wait, ulong* submissionIndex);
}
