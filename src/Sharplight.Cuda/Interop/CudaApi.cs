using System.Runtime.InteropServices;
using Sharplight.Runtime;

namespace Sharplight.Cuda.Interop;

/// <summary>
/// The CUDA driver API (<c>libcuda.so.1</c> / <c>nvcuda.dll</c>, installed with the NVIDIA driver), as far as the provider uses it.
/// <see cref="CudaLibraries.EnsureResolver"/> must run before the first call. Every function returns a <c>CUresult</c>
/// (<see cref="Check"/>). Device pointers are <c>CUdeviceptr</c> (64-bit); contexts, streams, events, modules and functions are handles.
/// </summary>
internal static unsafe partial class CudaApi
{
    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuInit(uint flags);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuDriverGetVersion(int* version);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuGetErrorString(int result, byte** text);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuDeviceGetCount(int* count);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuDeviceGet(int* device, int ordinal);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuDeviceGetName(byte* name, int length, int device);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuDeviceTotalMem_v2")]
    public static partial int cuDeviceTotalMem(nuint* bytes, int device);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuDeviceGetAttribute(int* value, CuDeviceAttribute attribute, int device);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuDeviceGetUuid_v2")]
    public static partial int cuDeviceGetUuid(byte* uuid, int device);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuDevicePrimaryCtxRetain(nint* context, int device);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuDevicePrimaryCtxRelease_v2")]
    public static partial int cuDevicePrimaryCtxRelease(int device);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuDevicePrimaryCtxReset_v2")]
    public static partial int cuDevicePrimaryCtxReset(int device);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuCtxSetCurrent(nint context);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuMemGetInfo_v2")]
    public static partial int cuMemGetInfo(nuint* free, nuint* total);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuMemAlloc_v2")]
    public static partial int cuMemAlloc(ulong* pointer, nuint bytes);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuMemFree_v2")]
    public static partial int cuMemFree(ulong pointer);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuMemAllocHost_v2")]
    public static partial int cuMemAllocHost(void** pointer, nuint bytes);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuMemFreeHost(void* pointer);

    // No synchronous cuMemcpyHtoD / cuMemcpyDtoH: they run on the legacy stream, which fails while another thread captures a graph
    // (CUDA_ERROR_STREAM_CAPTURE_IMPLICIT). Copies go on a segment's or the device's stream and are waited for there.

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuMemcpyHtoDAsync_v2")]
    public static partial int cuMemcpyHtoDAsync(ulong destination, void* source, nuint bytes, nint stream);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuMemcpyDtoHAsync_v2")]
    public static partial int cuMemcpyDtoHAsync(void* destination, ulong source, nuint bytes, nint stream);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuMemcpyDtoDAsync_v2")]
    public static partial int cuMemcpyDtoDAsync(ulong destination, ulong source, nuint bytes, nint stream);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuMemsetD8Async(ulong destination, byte value, nuint count, nint stream);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuStreamCreate(nint* stream, uint flags);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuStreamDestroy_v2")]
    public static partial int cuStreamDestroy(nint stream);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuStreamSynchronize(nint stream);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuStreamQuery(nint stream);

    /// <summary><c>CU_STREAM_CAPTURE_MODE_THREAD_LOCAL</c>: only this thread's unsafe calls are prohibited during a capture.</summary>
    public const int CaptureModeThreadLocal = 1;

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuStreamBeginCapture_v2")]
    public static partial int cuStreamBeginCapture(nint stream, int mode);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuStreamEndCapture(nint stream, nint* graph);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuGraphInstantiateWithFlags(nint* exec, nint graph, ulong flags);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuGraphLaunch(nint exec, nint stream);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuGraphExecDestroy(nint exec);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuGraphDestroy(nint graph);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuEventCreate(nint* evt, uint flags);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuEventDestroy_v2")]
    public static partial int cuEventDestroy(nint evt);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuEventRecord(nint evt, nint stream);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuEventRecordWithFlags(nint evt, nint stream, uint flags);

    /// <summary>CUDA 13's batched copies (<c>cuMemcpyBatchAsync_v2</c>; drivers before 13.0 export another signature).</summary>
    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuMemcpyBatchAsync_v2")]
    public static partial int cuMemcpyBatchAsync(ulong* destinations, ulong* sources, nuint* sizes, nuint count, MemcpyAttributes* attributes,
        nuint* attributeIndices, nuint attributeCount, nint stream);

    /// <summary>The first driver version with <see cref="cuMemcpyBatchAsync"/> in this form (13.0).</summary>
    public const int BatchCopyDriverVersion = 13000;

    /// <summary><c>CU_MEMCPY_SRC_ACCESS_ORDER_STREAM</c>: a batched copy reads its source in stream order.</summary>
    public const int MemcpySourceAccessOrderStream = 1;

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuEventSynchronize(nint evt);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuStreamWaitEvent(nint stream, nint evt, uint flags);

    /// <summary>Queues a host function on a stream (it runs on a driver thread in stream order and must make no CUDA calls).</summary>
    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuLaunchHostFunc(nint stream, delegate* unmanaged[Cdecl]<void*, void> function, void* userData);

    /// <summary>
    /// Makes later work on <paramref name="stream"/> wait until the 32-bit word at <paramref name="address"/> satisfies the condition
    /// (<see cref="StreamWaitValueGeq"/>: <c>(int)(*address - value) &gt;= 0</c>); the device polls the word, so host-mapped memory written by the CPU releases it.
    /// </summary>
    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuStreamWaitValue32_v2")]
    public static partial int cuStreamWaitValue32(nint stream, ulong address, uint value, uint flags);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuMemHostGetDevicePointer_v2")]
    public static partial int cuMemHostGetDevicePointer(ulong* pointer, void* host, uint flags);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuMemHostRegister_v2")]
    public static partial int cuMemHostRegister(void* pointer, nuint bytes, uint flags);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuMemHostUnregister(void* pointer);

    /// <summary>
    /// Prefetches a range of managed or (with <c>CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS</c>) pageable memory to a location. Of a
    /// shared file mapping it migrates nothing but sets up the device's mappings of the pages, so that kernels then read them without faults (#1432).
    /// </summary>
    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuMemPrefetchAsync_v2")]
    public static partial int cuMemPrefetchAsync(ulong pointer, nuint bytes, CuMemLocation location, uint flags, nint stream);

    /// <summary><c>CU_MEM_LOCATION_TYPE_DEVICE</c>.</summary>
    public const int MemLocationTypeDevice = 1;

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuEventElapsedTime(float* milliseconds, nint start, nint end);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuModuleLoadData(nint* module, void* image);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuModuleUnload(nint module);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuModuleGetFunction(nint* function, nint module, byte* name);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuFuncGetAttribute(int* value, int attribute, nint function);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuFuncSetAttribute(nint function, int attribute, int value);

    /// <summary>
    /// Encodes a tiled tensor map (<c>CUtensorMap</c>, 128 bytes) for tensor copies into shared memory
    /// (<c>cp.async.bulk.tensor</c>, compute capability 9.0 and later).
    /// </summary>
    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuTensorMapEncodeTiled(void* tensorMap, int dataType, uint rank, ulong globalAddress, ulong* globalDims,
        ulong* globalStrides, uint* boxDims, uint* elementStrides, int interleave, int swizzle, int l2Promotion, int oobFill);

    /// <summary><c>CU_TENSOR_MAP_DATA_TYPE_UINT8</c>.</summary>
    public const int TensorMapUInt8 = 0;

    /// <summary><c>CU_TENSOR_MAP_SWIZZLE_NONE</c>.</summary>
    public const int TensorMapSwizzleNone = 0;

    /// <summary><c>CU_TENSOR_MAP_SWIZZLE_64B</c>.</summary>
    public const int TensorMapSwizzle64 = 2;

    /// <summary><c>CU_TENSOR_MAP_SWIZZLE_128B</c>.</summary>
    public const int TensorMapSwizzle128 = 3;

    /// <summary><c>CU_TENSOR_MAP_L2_PROMOTION_L2_256B</c>.</summary>
    public const int TensorMapL2Promotion256 = 3;

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuLaunchKernel(nint function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ,
        uint sharedMemoryBytes, nint stream, void** parameters, void** extra);

    /// <summary><c>CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION</c>.</summary>
    public const int LaunchAttributeProgrammaticStreamSerialization = 6;

    /// <summary>
    /// <c>cuLaunchKernelEx</c> (CUDA 12.0 and later drivers): a launch with attributes (<see cref="CuLaunchConfig"/>). Resolved lazily: an older
    /// driver throws <see cref="EntryPointNotFoundException"/> at the first call.
    /// </summary>
    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuLaunchKernelEx(CuLaunchConfig* config, nint function, void** parameters, void** extra);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuOccupancyMaxActiveBlocksPerMultiprocessor(int* blocks, nint function, int blockSize, nuint dynamicSharedBytes);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuLinkCreate_v2")]
    public static partial int cuLinkCreate(uint optionCount, CuJitOption* options, void** values, nint* state);

    [LibraryImport(CudaLibraries.Driver, EntryPoint = "cuLinkAddData_v2")]
    public static partial int cuLinkAddData(nint state, int type, void* data, nuint size, byte* name, uint optionCount, CuJitOption* options, void** values);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuLinkComplete(nint state, void** cubin, nuint* size);

    [LibraryImport(CudaLibraries.Driver)]
    public static partial int cuLinkDestroy(nint state);

    /// <summary><c>CU_JIT_INPUT_PTX</c>: the input type of PTX for <see cref="cuLinkAddData"/>.</summary>
    public const int JitInputPtx = 1;

    /// <summary><c>CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK</c>.</summary>
    public const int FunctionMaxThreadsPerBlock = 0;

    /// <summary><c>CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES</c>: the function's static shared memory per block.</summary>
    public const int FunctionSharedSizeBytes = 1;

    /// <summary><c>CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES</c>.</summary>
    public const int FunctionMaxDynamicSharedSizeBytes = 8;

    /// <summary><c>CU_FUNC_ATTRIBUTE_NUM_REGS</c>.</summary>
    public const int FunctionRegisters = 4;

    /// <summary><c>CU_EVENT_DEFAULT</c>: an event that records timing.</summary>
    public const uint EventDefault = 0;

    /// <summary><c>CU_EVENT_DISABLE_TIMING</c>.</summary>
    public const uint EventDisableTiming = 2;

    /// <summary><c>CU_STREAM_NON_BLOCKING</c>: the stream does not synchronize with the legacy default stream.</summary>
    public const uint StreamNonBlocking = 1;

    /// <summary><c>CUDA_ERROR_NOT_READY</c>: the queried work has not completed yet.</summary>
    public const int ErrorNotReady = 600;

    /// <summary><c>CUDA_ERROR_OUT_OF_MEMORY</c>.</summary>
    public const int ErrorOutOfMemory = 2;

    /// <summary><c>CU_EVENT_RECORD_EXTERNAL</c>: a record during stream capture becomes an event record node of the graph.</summary>
    public const uint EventRecordExternal = 1;

    /// <summary><c>CU_STREAM_WAIT_VALUE_GEQ</c>: <see cref="cuStreamWaitValue32"/> waits until the word reaches the value (cyclically).</summary>
    public const uint StreamWaitValueGeq = 0;

    /// <summary><c>CU_MEMHOSTREGISTER_READ_ONLY</c>: the device only reads the registered memory (allows read-only file mappings).</summary>
    public const uint MemHostRegisterReadOnly = 8;

    /// <summary>The device whose context the calling thread made current last (<see cref="CudaDevice.Enter"/>), for <see cref="Failure"/>.</summary>
    [ThreadStatic]
    private static CudaDevice? t_current;

    /// <summary>The device whose context is current on the calling thread, as far as <see cref="CudaDevice.Enter"/> set it.</summary>
    internal static CudaDevice? Current
    {
        get => t_current;
        set => t_current = value;
    }

    /// <summary>
    /// Whether a <c>CUresult</c> leaves the context unusable: every later call in it fails the same way until the process (or the primary
    /// context's reset) ends it. 46 device unavailable, 214 uncorrectable ECC error, 700 illegal address, 702 launch timeout, 714 hardware
    /// stack error, 715 illegal instruction, 716 misaligned address, 717 invalid address space, 718 invalid program counter, 719 launch
    /// failed, 999 unknown.
    /// </summary>
    /// <param name="result">The <c>CUresult</c>.</param>
    public static bool LeavesContextUnusable(int result)
        => result is 46 or 214 or 700 or 702 or 714 or 715 or 716 or 717 or 718 or 719 or 999;

    /// <summary>
    /// The exception of a failed call: <see cref="DeviceLostException"/> (with the <see cref="CudaException"/> inside) when the result leaves the
    /// context unusable (every later call in the context then fails with it too, so each model on the device sees the loss), else a
    /// <see cref="CudaException"/>.
    /// </summary>
    /// <param name="result">The <c>CUresult</c> of the call.</param>
    /// <param name="message">What failed, with the driver's description of the code.</param>
    /// <param name="device">The device the call ran on, or null for the thread's current one.</param>
    public static Exception Failure(int result, string message, CudaDevice? device = null)
    {
        var error = new CudaException(result, message);
        if (!LeavesContextUnusable(result))
        {
            return error;
        }

        device ??= Current;
        if (device is null)
        {
            return new DeviceLostException("CUDA device", message, error);
        }

        return new DeviceLostException(device, message, error);
    }

    /// <summary>Throws for a failed call (<see cref="Failure"/>: <see cref="DeviceLostException"/> or <see cref="CudaException"/>).</summary>
    /// <param name="result">The <c>CUresult</c> of the call.</param>
    /// <param name="what">The call, for the message.</param>
    public static void Check(int result, string what)
    {
        if (result != (int)CuResult.Success)
        {
            throw Failure(result, $"CUDA {what} failed: {ErrorText(result)}");
        }
    }

    /// <summary>The driver's name and description of a <c>CUresult</c>.</summary>
    public static string ErrorText(int result)
    {
        byte* text = null;
        string description = cuGetErrorString(result, &text) == 0 && text != null ? Marshal.PtrToStringUTF8((nint)text) ?? "" : "unknown error";
        return $"{description} ({result})";
    }
}
