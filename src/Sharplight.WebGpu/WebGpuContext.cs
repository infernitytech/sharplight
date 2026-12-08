using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using Sharplight.WebGpu.Interop;

namespace Sharplight.WebGpu;

/// <summary>
/// A synchronous wrapper of one WebGPU adapter, device and queue over the standard <c>webgpu.h</c> API: buffers, WGSL compute pipelines,
/// bind groups and batched dispatches. Not thread-safe. Errors the device reports outside a call (uncaptured validation errors, device
/// loss) are raised as <see cref="WebGpuException"/> by the next call. Handles returned by the <c>Create*</c> methods belong to the caller
/// (<c>Release*</c>); everything else is released by <see cref="Dispose"/>.
/// </summary>
internal sealed unsafe class WebGpuContext : IDisposable
{
    private const ulong CopyAlignment = 4;

    // Immediate data used for launch parameters (#2292): a parameter block is 256 bytes (WgslGridFold.ParameterBlock), Vulkan guarantees 128.
    private const uint MaxImmediateBytes = 256;
    private const uint MinImmediateBytes = 128;
    private static readonly TimeSpan s_pollTimeout = TimeSpan.FromMinutes(2);

    // Launch parameters as immediate data where the implementation has it (#2292); off = always the parameter buffer.
    private static readonly bool s_immediates = Sharplight.Runtime.FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_IMMEDIATES") ?? true;

    private readonly WebGpuErrorSink _errors = new();
    private GCHandle _errorsHandle;
    private nint _instance;
    private nint _adapter;
    private nint _device;
    private nint _queue;
    private nint _encoder;
    private nint _pass;
    private nint _passPipeline;
    private nint _passBindGroup;
    private nint _staging;
    private ulong _stagingSize;
    private bool _disposed;
    private bool _pollsEvents;

    private WebGpuContext()
    {
        AdapterInfo = new WebGpuAdapterInfo(string.Empty, string.Empty, string.Empty, string.Empty, WgpuBackendType.Undefined, WgpuAdapterType.Unknown, 0, 0, 0, 0);
    }

    /// <summary>What the implementation reports about the adapter.</summary>
    public WebGpuAdapterInfo AdapterInfo { get; private set; }

    /// <summary>The limits of the device (the adapter's maximum for the compute-relevant ones).</summary>
    public WgpuLimits Limits { get; private set; }

    /// <summary>Whether the device was created with <c>shader-f16</c>.</summary>
    public bool HasF16 { get; private set; }

    /// <summary>Whether the device writes timestamps (<c>timestamp-query</c>: per-launch GPU times when profiling).</summary>
    public bool HasTimestamps { get; private set; }

    /// <summary>
    /// The bytes of immediate data a pipeline may declare (#2292: wgpu-native's <c>Immediates</c> feature, push constants on Vulkan;
    /// at most 256), or 0 when the device has none and kernels read their parameters from a storage buffer.
    /// </summary>
    public uint ImmediateBytes { get; private set; }

    /// <summary>Whether the device was created with <c>subgroups</c>.</summary>
    public bool HasSubgroups { get; private set; }

    /// <summary>
    /// Whether the shader compiler takes WGSL's <c>packed_4x8_integer_dot_product</c> (<c>dot4I8Packed</c>), which the integer-dot
    /// matvec (mmvq.slang) compiles to (#2462): on the desktop, where naga (wgpu-native) and Tint (Dawn) both have it. Not asked through
    /// <c>wgpuInstanceHasWGSLLanguageFeature</c>: wgpu-native v29 exports it but aborts the process ("not implemented"). The browser build
    /// leaves it off until a browser target asks the page. Says nothing about the hardware: compilers emulate it where the GPU has no packed
    /// dot product (<see cref="WebGpuAdapterSummary.IntDot"/> decides).
    /// </summary>
    public bool HasPackedIntDot => !OperatingSystem.IsBrowser();

    /// <summary>
    /// True when subgroups come from WebGPU's standard <c>subgroups</c> feature, whose WGSL needs the <c>enable subgroups;</c> directive;
    /// false for wgpu-native's own subgroup feature, whose shader compiler rejects the directive.
    /// </summary>
    public bool StandardSubgroups { get; private set; }

    /// <summary>
    /// The subgroup sizes compute shaders of this device run with, measured by a probe shader (<c>subgroup_size</c> of 256
    /// invocations in 64 workgroups of four sizes); (0, 0) without subgroups. WebGPU does not let a shader choose its subgroup size, and
    /// the kernels are compiled for one, so the provider needs min = max.
    /// </summary>
    public (uint Min, uint Max) ProbeSubgroupSize()
    {
        if (!HasSubgroups)
        {
            return (0, 0);
        }

        const int Groups = 16;
        uint min = uint.MaxValue;
        uint max = 0;
        foreach (int threads in new[] { 64, 128, 256, 32 })
        {
            string wgsl = (StandardSubgroups ? "enable subgroups;\n" : "") +
                "@group(0) @binding(0) var<storage, read> unused: array<u32>;\n" +
                "@group(0) @binding(1) var<storage, read_write> sizes: array<u32>;\n" +
                $"@compute @workgroup_size({threads}) fn main(@builtin(subgroup_size) sg: u32, @builtin(global_invocation_id) id: vec3<u32>) {{ sizes[id.x] = sg; }}\n";
            var (pipeline, layout) = CreateComputePipeline(wgsl, "main", 1);
            nint parameters = CreateBuffer(16, WgpuBufferUsage.Storage | WgpuBufferUsage.CopyDst);
            ulong bytes = (ulong)(threads * Groups * 4);
            nint output = CreateBuffer(bytes, WgpuBufferUsage.Storage | WgpuBufferUsage.CopySrc | WgpuBufferUsage.CopyDst);
            nint group = CreateBindGroup(layout, [new WebGpuBinding(0, parameters, 0, 16), new WebGpuBinding(1, output, 0, bytes)]);
            try
            {
                Dispatch(pipeline, group, Groups, 1, 1);
                var sizes = new uint[threads * Groups];
                ReadBuffer(output, 0, System.Runtime.InteropServices.MemoryMarshal.AsBytes(sizes.AsSpan()));
                foreach (uint size in sizes)
                {
                    min = Math.Min(min, size);
                    max = Math.Max(max, size);
                }
            }
            finally
            {
                ReleaseBindGroup(group);
                ReleaseBuffer(output);
                ReleaseBuffer(parameters);
                ReleasePipeline(pipeline);
                ReleaseBindGroupLayout(layout);
            }
        }

        return (min, max);
    }

    /// <summary>Creates the instance, picks a high-performance adapter and opens a device on it.</summary>
    /// <param name="forceFallback">True to ask for the fallback (software) adapter only.</param>
    /// <param name="context">The context, or null on failure.</param>
    /// <param name="error">Why no context could be created, or null.</param>
    /// <returns>True when a device is ready.</returns>
    public static bool TryCreate(bool forceFallback, out WebGpuContext? context, out string? error)
    {
        WebGpuContext candidate = new();
        try
        {
            WebGpuLibrary.EnsureResolver();
            error = candidate.Initialize(forceFallback);
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException or WebGpuException)
        {
            error = e.Message;
        }

        if (error is not null)
        {
            candidate.Dispose();
            context = null;
            return false;
        }

        context = candidate;
        return true;
    }

    /// <summary>Creates a buffer.</summary>
    /// <param name="size">The size in bytes; rounded up to a multiple of 4 (WebGPU copies work in words).</param>
    /// <param name="usage">The usage flags.</param>
    /// <returns>The buffer handle; release it with <see cref="ReleaseBuffer"/>.</returns>
    public nint CreateBuffer(ulong size, WgpuBufferUsage usage)
    {
        ThrowIfFaulted();
        WgpuBufferDescriptor descriptor = new()
        {
            Usage = usage,
            Size = Math.Max(CopyAlignment, AlignUp(size)),
        };
        nint buffer = WgpuApi.wgpuDeviceCreateBuffer(_device, &descriptor);
        ThrowIfFaulted();
        if (buffer == 0)
        {
            throw new WebGpuException($"WebGPU could not create a buffer of {descriptor.Size} bytes.");
        }

        return buffer;
    }

    /// <summary>Destroys a buffer and frees its handle; pending work on it must have been submitted.</summary>
    /// <param name="buffer">The buffer handle.</param>
    public void ReleaseBuffer(nint buffer)
    {
        WgpuApi.wgpuBufferDestroy(buffer);
        WgpuApi.wgpuBufferRelease(buffer);
    }

    /// <summary>Writes bytes into a buffer (queued; ordered before later submissions).</summary>
    /// <param name="buffer">A buffer with <see cref="WgpuBufferUsage.CopyDst"/>.</param>
    /// <param name="offset">Byte offset, a multiple of 4.</param>
    /// <param name="data">The bytes; the length must be a multiple of 4.</param>
    public void WriteBuffer(nint buffer, ulong offset, ReadOnlySpan<byte> data)
    {
        ThrowIfFaulted();
        EndOpenWork();
        WorkEpoch++;
        fixed (byte* source = data)
        {
            WgpuApi.wgpuQueueWriteBuffer(_queue, buffer, offset, source, (nuint)data.Length);
        }

        ThrowIfFaulted();
    }

    /// <summary>Copies a buffer range into managed memory: submits the pending work, then maps a staging buffer and waits.</summary>
    /// <param name="buffer">A buffer with <see cref="WgpuBufferUsage.CopySrc"/>.</param>
    /// <param name="offset">Byte offset, a multiple of 4.</param>
    /// <param name="destination">Receives the bytes; the length must be a multiple of 4.</param>
    public void ReadBuffer(nint buffer, ulong offset, Span<byte> destination)
    {
        ThrowIfFaulted();
        if (destination.IsEmpty)
        {
            return;
        }

        ulong size = (ulong)destination.Length;
        EnsureStaging(size);
        // Not CopyBuffer: a read changes no storage buffer, so it leaves WorkEpoch (earlier read-back copies stay valid).
        EndPass();
        EnsureEncoder();
        WgpuApi.wgpuCommandEncoderCopyBufferToBuffer(_encoder, buffer, offset, _staging, 0, size);
        Flush();
        ReadMapped(_staging, 0, destination);
    }

    /// <summary>
    /// Copies a range of a read-back buffer (<see cref="WgpuBufferUsage.MapRead"/>) into managed memory: maps it, waits until the
    /// submitted work that writes it finished, copies and unmaps. Submits nothing: the copy into the buffer must already be submitted.
    /// </summary>
    /// <param name="staging">A buffer with <see cref="WgpuBufferUsage.MapRead"/>, not mapped.</param>
    /// <param name="offset">Byte offset, a multiple of 8.</param>
    /// <param name="destination">Receives the bytes; the length must be a multiple of 4.</param>
    public void ReadMapped(nint staging, ulong offset, Span<byte> destination)
    {
        ThrowIfFaulted();
        if (destination.IsEmpty)
        {
            return;
        }

        ulong size = (ulong)destination.Length;
        WgpuCallbackResult result = new();
        GCHandle state = GCHandle.Alloc(result);
        try
        {
            WgpuFuture future = WgpuApi.wgpuBufferMapAsync(staging, WgpuMapMode.Read, (nuint)offset, (nuint)size, WgpuCallbacks.BufferMap(state));
            Wait(future, result, "mapping the read-back buffer");
        }
        finally
        {
            state.Free();
        }

        ThrowIfFaulted();
        if (result.Status != (int)WgpuMapAsyncStatus.Success)
        {
            throw new WebGpuException($"WebGPU buffer map failed ({(WgpuMapAsyncStatus)result.Status}): {result.Message}");
        }

        void* mapped = WgpuApi.wgpuBufferGetConstMappedRange(staging, (nuint)offset, (nuint)size);
        new ReadOnlySpan<byte>(mapped, destination.Length).CopyTo(destination);
        WgpuApi.wgpuBufferUnmap(staging);
    }

    /// <summary>
    /// Counts the recorded or queued operations that can change a storage buffer (dispatches, copies, clears, queue writes, query resolves;
    /// not <see cref="ReadBuffer"/>): a copy made at a value of it still holds the source's bytes while the value is unchanged (#2475).
    /// </summary>
    public long WorkEpoch { get; private set; }

    /// <summary>
    /// Compiles a WGSL compute shader into a pipeline with an explicit layout in bind group 0: binding 0 is a read-only storage buffer
    /// (parameters), bindings 1 to <paramref name="storageBindings"/> are storage buffers (read-write unless in <paramref name="readOnlyMask"/>).
    /// </summary>
    /// <param name="wgsl">The WGSL source.</param>
    /// <param name="entryPoint">The compute entry point's name.</param>
    /// <param name="storageBindings">The number of storage buffers (bindings 1..N).</param>
    /// <param name="readOnlyMask">The buffer slots (bit k = binding 1 + k) the shader declares <c>var&lt;storage, read&gt;</c>.</param>
    /// <returns>The pipeline and its bind group layout; release them with <see cref="ReleasePipeline"/> and <see cref="ReleaseBindGroupLayout"/>.</returns>
    /// <exception cref="WebGpuException">The shader does not compile or the pipeline is invalid; the message carries the compiler's text.</exception>
    /// <param name="immediateBytes">The bytes of immediate data the shader declares (at most <see cref="ImmediateBytes"/>); nonzero leaves
    /// binding 0 (the parameters) out of the layout.</param>
    public (nint Pipeline, nint BindGroupLayout) CreateComputePipeline(string wgsl, string entryPoint, int storageBindings, uint readOnlyMask = 0, uint immediateBytes = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(storageBindings);
        ThrowIfFaulted();
        WgpuApi.wgpuDevicePushErrorScope(_device, WgpuErrorFilter.Validation);

        nint module = 0;
        nint layout = 0;
        nint pipelineLayout = 0;
        nint pipeline = 0;
        byte[] source = Encoding.UTF8.GetBytes(wgsl);
        byte[] entry = Encoding.UTF8.GetBytes(entryPoint);
        fixed (byte* sourcePointer = source)
        fixed (byte* entryPointer = entry)
        {
            WgpuShaderSourceWGSL wgslSource = new()
            {
                Chain = new WgpuChainedStruct { SType = WgpuSType.ShaderSourceWGSL },
                Code = new WgpuStringView { Data = sourcePointer, Length = (nuint)source.Length },
            };
            WgpuShaderModuleDescriptor moduleDescriptor = new() { NextInChain = (WgpuChainedStruct*)&wgslSource };
            module = WgpuApi.wgpuDeviceCreateShaderModule(_device, &moduleDescriptor);

            int first = immediateBytes > 0 ? 1 : 0;
            int entryCount = storageBindings + 1 - first;
            WgpuBindGroupLayoutEntry[] entries = new WgpuBindGroupLayoutEntry[entryCount];
            for (int e = 0; e < entryCount; e++)
            {
                int i = e + first;
                entries[e].Binding = (uint)i;
                entries[e].Visibility = WgpuShaderStage.Compute;
                bool readOnly = i == 0 || (i <= 32 && (readOnlyMask & (1u << (i - 1))) != 0);
                entries[e].Buffer.Type = readOnly ? WgpuBufferBindingType.ReadOnlyStorage : WgpuBufferBindingType.Storage;
            }

            fixed (WgpuBindGroupLayoutEntry* entryArray = entries)
            {
                WgpuBindGroupLayoutDescriptor layoutDescriptor = new() { EntryCount = (nuint)entryCount, Entries = entryArray };
                layout = WgpuApi.wgpuDeviceCreateBindGroupLayout(_device, &layoutDescriptor);
            }

            WgpuPipelineLayoutExtras extras = new() { Chain = new WgpuChainedStruct { SType = WgpuSType.PipelineLayoutExtras }, ImmediateDataSize = immediateBytes };
            WgpuPipelineLayoutDescriptor pipelineLayoutDescriptor = new()
            {
                NextInChain = immediateBytes > 0 ? &extras.Chain : null,
                BindGroupLayoutCount = 1,
                BindGroupLayouts = &layout,
                ImmediateSize = immediateBytes,
            };
            pipelineLayout = WgpuApi.wgpuDeviceCreatePipelineLayout(_device, &pipelineLayoutDescriptor);

            WgpuComputePipelineDescriptor pipelineDescriptor = new()
            {
                Layout = pipelineLayout,
                Compute = new WgpuComputeState
                {
                    Module = module,
                    EntryPoint = new WgpuStringView { Data = entryPointer, Length = (nuint)entry.Length },
                },
            };
            pipeline = WgpuApi.wgpuDeviceCreateComputePipeline(_device, &pipelineDescriptor);
        }

        string? validation = PopErrorScope();
        WgpuApi.wgpuPipelineLayoutRelease(pipelineLayout);
        WgpuApi.wgpuShaderModuleRelease(module);

        string? failure = validation;
        if (failure is null && pipeline != 0 && layout != 0)
        {
            return (pipeline, layout);
        }

        if (pipeline != 0)
        {
            WgpuApi.wgpuComputePipelineRelease(pipeline);
        }

        if (layout != 0)
        {
            WgpuApi.wgpuBindGroupLayoutRelease(layout);
        }

        throw new WebGpuException($"WebGPU could not create the compute pipeline '{entryPoint}': {failure ?? "no pipeline was returned"}");
    }

    /// <summary>Releases a pipeline.</summary>
    /// <param name="pipeline">The pipeline handle.</param>
    public void ReleasePipeline(nint pipeline)
    {
        WgpuApi.wgpuComputePipelineRelease(pipeline);
    }

    /// <summary>Releases a bind group layout.</summary>
    /// <param name="layout">The layout handle.</param>
    public void ReleaseBindGroupLayout(nint layout)
    {
        WgpuApi.wgpuBindGroupLayoutRelease(layout);
    }

    /// <summary>Creates a bind group for a layout of <see cref="CreateComputePipeline"/>.</summary>
    /// <param name="layout">The bind group layout.</param>
    /// <param name="bindings">One entry per binding of the layout.</param>
    /// <returns>The bind group handle; release it with <see cref="ReleaseBindGroup"/>.</returns>
    public nint CreateBindGroup(nint layout, ReadOnlySpan<WebGpuBinding> bindings)
    {
        ThrowIfFaulted();
        WgpuBindGroupEntry[] entries = new WgpuBindGroupEntry[bindings.Length];
        for (int i = 0; i < entries.Length; i++)
        {
            entries[i].Binding = bindings[i].Binding;
            entries[i].Buffer = bindings[i].Buffer;
            entries[i].Offset = bindings[i].Offset;
            entries[i].Size = bindings[i].Size;
        }

        nint group;
        fixed (WgpuBindGroupEntry* entryArray = entries)
        {
            WgpuBindGroupDescriptor descriptor = new() { Layout = layout, EntryCount = (nuint)entries.Length, Entries = entryArray };
            group = WgpuApi.wgpuDeviceCreateBindGroup(_device, &descriptor);
        }

        ThrowIfFaulted();
        return group;
    }

    /// <summary>Releases a bind group.</summary>
    /// <param name="bindGroup">The bind group handle.</param>
    public void ReleaseBindGroup(nint bindGroup)
    {
        WgpuApi.wgpuBindGroupRelease(bindGroup);
    }

    /// <summary>Records a dispatch into the open command batch (started on demand; consecutive dispatches share one compute pass).</summary>
    /// <param name="pipeline">The pipeline.</param>
    /// <param name="bindGroup">The bind group set at group 0.</param>
    /// <param name="x">Workgroups in X.</param>
    /// <param name="y">Workgroups in Y.</param>
    /// <param name="z">Workgroups in Z.</param>
    /// <param name="immediates">The pipeline's immediate data (empty when it has none).</param>
    public void Dispatch(nint pipeline, nint bindGroup, uint x, uint y, uint z, ReadOnlySpan<byte> immediates = default)
    {
        ThrowIfFaulted();
        if (_pass == 0)
        {
            EnsureEncoder();
            WgpuComputePassDescriptor passDescriptor = default;
            _pass = WgpuApi.wgpuCommandEncoderBeginComputePass(_encoder, &passDescriptor);
            _passPipeline = 0;
            _passBindGroup = 0;
        }

        if (_passPipeline != pipeline)
        {
            WgpuApi.wgpuComputePassEncoderSetPipeline(_pass, pipeline);
            _passPipeline = pipeline;
        }

        if (_passBindGroup != bindGroup)
        {
            WgpuApi.wgpuComputePassEncoderSetBindGroup(_pass, 0, bindGroup, 0, null);
            _passBindGroup = bindGroup;
        }

        SetImmediates(_pass, immediates);
        WgpuApi.wgpuComputePassEncoderDispatchWorkgroups(_pass, x, y, z);
        WorkEpoch++;
    }

    /// <summary>
    /// Records a dispatch in a compute pass of its own that writes its start and end time to queries <paramref name="query"/> and
    /// <paramref name="query"/> + 1 of <paramref name="querySet"/> (profiling: <see cref="HasTimestamps"/>).
    /// </summary>
    /// <param name="pipeline">The pipeline.</param>
    /// <param name="bindGroup">The bind group set at group 0.</param>
    /// <param name="x">Workgroups in X.</param>
    /// <param name="y">Workgroups in Y.</param>
    /// <param name="z">Workgroups in Z.</param>
    /// <param name="querySet">A timestamp query set (<see cref="CreateTimestampQuerySet"/>).</param>
    /// <param name="query">The index of the start query.</param>
    /// <param name="immediates">The pipeline's immediate data (empty when it has none).</param>
    public void DispatchTimed(nint pipeline, nint bindGroup, uint x, uint y, uint z, nint querySet, uint query, ReadOnlySpan<byte> immediates = default)
    {
        ThrowIfFaulted();
        EndPass();
        EnsureEncoder();
        WgpuPassTimestampWrites writes = new() { QuerySet = querySet, BeginningOfPassWriteIndex = query, EndOfPassWriteIndex = query + 1 };
        WgpuComputePassDescriptor passDescriptor = new() { TimestampWrites = (nint)(&writes) };
        nint pass = WgpuApi.wgpuCommandEncoderBeginComputePass(_encoder, &passDescriptor);
        WgpuApi.wgpuComputePassEncoderSetPipeline(pass, pipeline);
        WgpuApi.wgpuComputePassEncoderSetBindGroup(pass, 0, bindGroup, 0, null);
        SetImmediates(pass, immediates);
        WgpuApi.wgpuComputePassEncoderDispatchWorkgroups(pass, x, y, z);
        WorkEpoch++;
        WgpuApi.wgpuComputePassEncoderEnd(pass);
        WgpuApi.wgpuComputePassEncoderRelease(pass);
    }

    private static void SetImmediates(nint pass, ReadOnlySpan<byte> immediates)
    {
        if (immediates.IsEmpty)
        {
            return;
        }

        fixed (byte* data = immediates)
        {
            WgpuApi.wgpuComputePassEncoderSetImmediates(pass, 0, (uint)immediates.Length, data);
        }
    }

    /// <summary>Creates a set of <paramref name="count"/> timestamp queries (needs <see cref="HasTimestamps"/>).</summary>
    /// <param name="count">The number of queries (at most 4,096).</param>
    /// <returns>The query set; release it with <see cref="ReleaseQuerySet"/>.</returns>
    public nint CreateTimestampQuerySet(uint count)
    {
        ThrowIfFaulted();
        WgpuQuerySetDescriptor descriptor = new() { Type = WgpuQueryType.Timestamp, Count = count };
        nint set = WgpuApi.wgpuDeviceCreateQuerySet(_device, &descriptor);
        ThrowIfFaulted();
        return set != 0 ? set : throw new WebGpuException($"WebGPU could not create a set of {count} timestamp queries.");
    }

    /// <summary>Frees a query set's handle.</summary>
    /// <param name="querySet">The query set.</param>
    public void ReleaseQuerySet(nint querySet)
    {
        // Release only: wgpu-native v29 panics ("Cannot remove a vacant resource") on a release after wgpuQuerySetDestroy.
        WgpuApi.wgpuQuerySetRelease(querySet);
    }

    /// <summary>Records writing the first <paramref name="count"/> query results (8 bytes each, nanoseconds) into <paramref name="buffer"/>.</summary>
    /// <param name="querySet">The query set.</param>
    /// <param name="count">The number of queries.</param>
    /// <param name="buffer">A buffer with <see cref="WgpuBufferUsage.QueryResolve"/>.</param>
    public void ResolveQuerySet(nint querySet, uint count, nint buffer)
    {
        ThrowIfFaulted();
        EndPass();
        EnsureEncoder();
        WgpuApi.wgpuCommandEncoderResolveQuerySet(_encoder, querySet, 0, count, buffer, 0);
        WorkEpoch++;
    }

    /// <summary>Records a buffer-to-buffer copy into the open command batch.</summary>
    /// <param name="source">Source buffer (<see cref="WgpuBufferUsage.CopySrc"/>).</param>
    /// <param name="sourceOffset">Byte offset, a multiple of 4.</param>
    /// <param name="destination">Destination buffer (<see cref="WgpuBufferUsage.CopyDst"/>).</param>
    /// <param name="destinationOffset">Byte offset, a multiple of 4.</param>
    /// <param name="size">Bytes to copy, a multiple of 4.</param>
    public void CopyBuffer(nint source, ulong sourceOffset, nint destination, ulong destinationOffset, ulong size)
    {
        ThrowIfFaulted();
        EndPass();
        EnsureEncoder();
        WgpuApi.wgpuCommandEncoderCopyBufferToBuffer(_encoder, source, sourceOffset, destination, destinationOffset, size);
        WorkEpoch++;
    }

    /// <summary>Records zero-filling of a buffer range into the open command batch.</summary>
    /// <param name="buffer">A buffer with <see cref="WgpuBufferUsage.CopyDst"/>.</param>
    /// <param name="offset">Byte offset, a multiple of 4.</param>
    /// <param name="size">Bytes to clear, a multiple of 4.</param>
    public void ClearBuffer(nint buffer, ulong offset, ulong size)
    {
        ThrowIfFaulted();
        EndPass();
        EnsureEncoder();
        WgpuApi.wgpuCommandEncoderClearBuffer(_encoder, buffer, offset, size);
        WorkEpoch++;
    }

    /// <summary>Finishes the open command batch and submits it to the queue; does not wait for it.</summary>
    public void Flush()
    {
        ThrowIfFaulted();
        EndOpenWork();
        ThrowIfFaulted();
    }

    /// <summary>
    /// Submits the open batch and the queue writes made since the last submission (an empty submission when there is no batch), so that
    /// the implementation can free their staging memory once they ran (#2186: streamed weights write gigabytes per execution).
    /// </summary>
    public void SubmitWrites()
    {
        ThrowIfFaulted();
        EndOpenWork();
        WgpuApi.wgpuQueueSubmit(_queue, 0, null);
        ThrowIfFaulted();
    }

    /// <summary>Submits the open batch and waits until the queue finished all submitted work.</summary>
    public void Synchronize()
    {
        Flush();
        WgpuCallbackResult result = new();
        GCHandle state = GCHandle.Alloc(result);
        try
        {
            WgpuFuture future = WgpuApi.wgpuQueueOnSubmittedWorkDone(_queue, WgpuCallbacks.QueueWorkDone(state));
            Wait(future, result, "waiting for the queue");
        }
        finally
        {
            state.Free();
        }

        ThrowIfFaulted();
        if (result.Status != (int)WgpuQueueWorkDoneStatus.Success)
        {
            throw new WebGpuException($"WebGPU queue work failed ({(WgpuQueueWorkDoneStatus)result.Status}): {result.Message}");
        }
    }

    /// <summary>Releases the device and the native instance; unsubmitted work is dropped. Buffers, pipelines and bind groups not released before stay with the device.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        if (_pass != 0)
        {
            WgpuApi.wgpuComputePassEncoderEnd(_pass);
            WgpuApi.wgpuComputePassEncoderRelease(_pass);
        }

        if (_encoder != 0)
        {
            WgpuApi.wgpuCommandEncoderRelease(_encoder);
        }

        if (_staging != 0)
        {
            ReleaseBuffer(_staging);
        }

        if (_queue != 0)
        {
            WgpuApi.wgpuQueueRelease(_queue);
        }

        if (_device != 0)
        {
            WgpuApi.wgpuDeviceDestroy(_device);
            WgpuApi.wgpuDeviceRelease(_device);
        }

        if (_adapter != 0)
        {
            WgpuApi.wgpuAdapterRelease(_adapter);
        }

        if (_instance != 0)
        {
            WgpuApi.wgpuInstanceRelease(_instance);
        }

        if (_errorsHandle.IsAllocated)
        {
            _errorsHandle.Free();
        }
    }

    private static ulong AlignUp(ulong value)
    {
        return (value + CopyAlignment - 1) & ~(CopyAlignment - 1);
    }

    private string? Initialize(bool forceFallback)
    {
        _errorsHandle = GCHandle.Alloc(_errors);
        string? error = CreateInstance();
        if (error is not null)
        {
            return error;
        }

        error = RequestAdapter(forceFallback);
        if (error is not null)
        {
            return error;
        }

        ReadAdapterInfo();
        return RequestDevice();
    }

    private string? CreateInstance()
    {
        _pollsEvents = WebGpuLibrary.HasExport("wgpuDevicePoll");
        if (_pollsEvents)
        {
            _instance = WgpuApi.wgpuCreateInstance(null);
        }
        else
        {
            WgpuInstanceFeatureName timedWait = WgpuInstanceFeatureName.TimedWaitAny;
            WgpuInstanceDescriptor descriptor = new() { RequiredFeatureCount = 1, RequiredFeatures = &timedWait };
            _instance = WgpuApi.wgpuCreateInstance(&descriptor);
        }

        return _instance == 0 ? "wgpuCreateInstance returned no instance." : null;
    }

    private string? RequestAdapter(bool forceFallback)
    {
        WgpuRequestAdapterOptions options = new()
        {
            PowerPreference = WgpuPowerPreference.HighPerformance,
            ForceFallbackAdapter = forceFallback ? 1u : 0u,
        };
        WgpuCallbackResult result = new();
        GCHandle state = GCHandle.Alloc(result);
        try
        {
            WgpuFuture future = WgpuApi.wgpuInstanceRequestAdapter(_instance, &options, WgpuCallbacks.RequestAdapter(state));
            Wait(future, result, "requesting an adapter");
        }
        finally
        {
            state.Free();
        }

        if (result.Status != (int)WgpuRequestAdapterStatus.Success || result.Handle == 0)
        {
            return $"No WebGPU adapter ({(WgpuRequestAdapterStatus)result.Status}): {result.Message}";
        }

        _adapter = result.Handle;
        return null;
    }

    private void ReadAdapterInfo()
    {
        WgpuAdapterInfo info = default;
        if (WgpuApi.wgpuAdapterGetInfo(_adapter, &info) != WgpuStatus.Success)
        {
            return;
        }

        AdapterInfo = new WebGpuAdapterInfo(
            WgpuCallbacks.Text(info.Vendor) ?? string.Empty,
            WgpuCallbacks.Text(info.Architecture) ?? string.Empty,
            WgpuCallbacks.Text(info.Device) ?? string.Empty,
            WgpuCallbacks.Text(info.Description) ?? string.Empty,
            info.BackendType,
            info.AdapterType,
            info.VendorID,
            info.DeviceID,
            info.SubgroupMinSize,
            info.SubgroupMaxSize);
        WgpuApi.wgpuAdapterInfoFreeMembers(info);
    }

    private string? RequestDevice()
    {
        WgpuLimits adapterLimits = default;
        if (WgpuApi.wgpuAdapterGetLimits(_adapter, &adapterLimits) != WgpuStatus.Success)
        {
            return "wgpuAdapterGetLimits failed.";
        }

        // Every field not listed stays "undefined" (all bits set), which asks for the spec default.
        WgpuLimits required = default;
        new Span<byte>(&required, sizeof(WgpuLimits)).Fill(0xFF);
        required.NextInChain = null;
        required.MaxStorageBufferBindingSize = adapterLimits.MaxStorageBufferBindingSize;
        required.MaxBufferSize = adapterLimits.MaxBufferSize;
        required.MaxStorageBuffersPerShaderStage = adapterLimits.MaxStorageBuffersPerShaderStage;
        required.MaxComputeWorkgroupStorageSize = adapterLimits.MaxComputeWorkgroupStorageSize;
        required.MaxComputeInvocationsPerWorkgroup = adapterLimits.MaxComputeInvocationsPerWorkgroup;
        required.MaxComputeWorkgroupSizeX = adapterLimits.MaxComputeWorkgroupSizeX;
        required.MaxComputeWorkgroupSizeY = adapterLimits.MaxComputeWorkgroupSizeY;
        required.MaxComputeWorkgroupSizeZ = adapterLimits.MaxComputeWorkgroupSizeZ;
        required.MaxComputeWorkgroupsPerDimension = adapterLimits.MaxComputeWorkgroupsPerDimension;
        required.MaxBindGroups = adapterLimits.MaxBindGroups;
        required.MaxBindingsPerBindGroup = adapterLimits.MaxBindingsPerBindGroup;

        WgpuFeatureName* features = stackalloc WgpuFeatureName[5];
        int featureCount = 0;
        if (WgpuApi.wgpuAdapterHasFeature(_adapter, WgpuFeatureName.TimestampQuery) != 0)
        {
            features[featureCount++] = WgpuFeatureName.TimestampQuery;
        }

        if (WgpuApi.wgpuAdapterHasFeature(_adapter, WgpuFeatureName.ShaderF16) != 0)
        {
            features[featureCount++] = WgpuFeatureName.ShaderF16;
        }

        if (WgpuApi.wgpuAdapterHasFeature(_adapter, WgpuFeatureName.Subgroups) != 0)
        {
            features[featureCount++] = WgpuFeatureName.Subgroups;
        }
        else if (WgpuApi.wgpuAdapterHasFeature(_adapter, WgpuFeatureName.NativeSubgroup) != 0)
        {
            features[featureCount++] = WgpuFeatureName.NativeSubgroup;
        }

        // wgpu-native's immediate data (#2292): its size is a native limit (WgpuNativeLimits), only asked for with the feature.
        WgpuNativeLimits nativeLimits = default;
        if (s_immediates && WebGpuLibrary.HasExport("wgpuComputePassEncoderSetImmediates")
            && WgpuApi.wgpuAdapterHasFeature(_adapter, WgpuFeatureName.NativeImmediates) != 0)
        {
            WgpuLimits probe = default;
            nativeLimits.Chain.SType = WgpuSType.NativeLimits;
            probe.NextInChain = &nativeLimits.Chain;
            if (WgpuApi.wgpuAdapterGetLimits(_adapter, &probe) == WgpuStatus.Success && nativeLimits.MaxImmediateSize >= MinImmediateBytes)
            {
                features[featureCount++] = WgpuFeatureName.NativeImmediates;
                nativeLimits.Chain.Next = null;
                nativeLimits.MaxImmediateSize = Math.Min(nativeLimits.MaxImmediateSize, MaxImmediateBytes);
                required.NextInChain = &nativeLimits.Chain;
            }
        }

        WgpuDeviceDescriptor descriptor = new()
        {
            RequiredFeatureCount = (nuint)featureCount,
            RequiredFeatures = features,
            RequiredLimits = &required,
            DeviceLostCallbackInfo = WgpuCallbacks.DeviceLost(_errorsHandle),
            UncapturedErrorCallbackInfo = WgpuCallbacks.UncapturedError(_errorsHandle),
        };

        WgpuCallbackResult result = new();
        GCHandle state = GCHandle.Alloc(result);
        try
        {
            WgpuFuture future = WgpuApi.wgpuAdapterRequestDevice(_adapter, &descriptor, WgpuCallbacks.RequestDevice(state));
            Wait(future, result, "requesting a device");
        }
        finally
        {
            state.Free();
        }

        if (result.Status != (int)WgpuRequestDeviceStatus.Success || result.Handle == 0)
        {
            return $"No WebGPU device ({(WgpuRequestDeviceStatus)result.Status}): {result.Message}";
        }

        _device = result.Handle;
        _queue = WgpuApi.wgpuDeviceGetQueue(_device);
        WgpuLimits deviceLimits = default;
        if (WgpuApi.wgpuDeviceGetLimits(_device, &deviceLimits) == WgpuStatus.Success)
        {
            Limits = deviceLimits;
        }

        HasTimestamps = WgpuApi.wgpuDeviceHasFeature(_device, WgpuFeatureName.TimestampQuery) != 0;
        ImmediateBytes = WgpuApi.wgpuDeviceHasFeature(_device, WgpuFeatureName.NativeImmediates) != 0 ? nativeLimits.MaxImmediateSize : 0;
        HasF16 = WgpuApi.wgpuDeviceHasFeature(_device, WgpuFeatureName.ShaderF16) != 0;
        StandardSubgroups = WgpuApi.wgpuDeviceHasFeature(_device, WgpuFeatureName.Subgroups) != 0;
        HasSubgroups = StandardSubgroups || WgpuApi.wgpuDeviceHasFeature(_device, WgpuFeatureName.NativeSubgroup) != 0;
        return null;
    }

    private void EnsureStaging(ulong size)
    {
        if (_staging != 0 && _stagingSize >= size)
        {
            return;
        }

        if (_staging != 0)
        {
            Flush();
            ReleaseBuffer(_staging);
            _staging = 0;
        }

        _staging = CreateBuffer(size, WgpuBufferUsage.MapRead | WgpuBufferUsage.CopyDst);
        _stagingSize = AlignUp(size);
    }

    private void EnsureEncoder()
    {
        if (_encoder == 0)
        {
            _encoder = WgpuApi.wgpuDeviceCreateCommandEncoder(_device, null);
        }
    }

    private void EndPass()
    {
        if (_pass == 0)
        {
            return;
        }

        WgpuApi.wgpuComputePassEncoderEnd(_pass);
        WgpuApi.wgpuComputePassEncoderRelease(_pass);
        _pass = 0;
        _passPipeline = 0;
        _passBindGroup = 0;
    }

    private void EndOpenWork()
    {
        EndPass();
        if (_encoder == 0)
        {
            return;
        }

        nint commands = WgpuApi.wgpuCommandEncoderFinish(_encoder, null);
        WgpuApi.wgpuCommandEncoderRelease(_encoder);
        _encoder = 0;
        WgpuApi.wgpuQueueSubmit(_queue, 1, &commands);
        WgpuApi.wgpuCommandBufferRelease(commands);
    }

    private string? PopErrorScope()
    {
        WgpuCallbackResult result = new();
        GCHandle state = GCHandle.Alloc(result);
        try
        {
            WgpuFuture future = WgpuApi.wgpuDevicePopErrorScope(_device, WgpuCallbacks.PopErrorScope(state));
            Wait(future, result, "popping an error scope");
        }
        finally
        {
            state.Free();
        }

        if (result.Status != (int)WgpuPopErrorScopeStatus.Success)
        {
            return $"error scope failed ({(WgpuPopErrorScopeStatus)result.Status}): {result.Message}";
        }

        return result.ErrorType == WgpuErrorType.NoError ? null : $"{result.ErrorType}: {result.Message}";
    }

    private void ThrowIfFaulted()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        string? failure = _errors.Take();
        if (failure is not null)
        {
            throw new WebGpuException(failure);
        }
    }

    /// <summary>
    /// Waits for a future. wgpu-native (recognized by its <c>wgpuDevicePoll</c> export) leaves <c>wgpuInstanceWaitAny</c> unimplemented (it
    /// panics), so there the callbacks, registered with <see cref="WgpuCallbackMode.AllowProcessEvents"/>, are driven by
    /// <c>wgpuDevicePoll</c> and <c>wgpuInstanceProcessEvents</c>; other implementations block in a timed <c>wgpuInstanceWaitAny</c>.
    /// </summary>
    private void Wait(WgpuFuture future, WgpuCallbackResult result, string what)
    {
        if (!_pollsEvents)
        {
            WgpuFutureWaitInfo info = new() { Future = future };
            WgpuWaitStatus status = WgpuApi.wgpuInstanceWaitAny(_instance, 1, &info, ulong.MaxValue);
            if (status != WgpuWaitStatus.Success)
            {
                throw new WebGpuException($"WebGPU failed {what}: wgpuInstanceWaitAny returned {status}.");
            }

            return;
        }

        long start = Stopwatch.GetTimestamp();
        while (!result.Completed)
        {
            if (Stopwatch.GetElapsedTime(start) > s_pollTimeout)
            {
                throw new WebGpuException($"WebGPU timed out {what}.");
            }

            if (_device != 0)
            {
                WgpuApi.wgpuDevicePoll(_device, 1, null);
            }

            WgpuApi.wgpuInstanceProcessEvents(_instance);
            if (!result.Completed)
            {
                Thread.Sleep(1);
            }
        }
    }
}
