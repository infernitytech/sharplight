using System.Runtime.InteropServices;
using System.Text;

namespace Sharplight.Cuda.Interop;

/// <summary>
/// The few NVML calls that read a GPU's free memory without a CUDA context (a context costs ~0.3-0.5 GB of the GPU's memory and
/// seconds to create): <c>nvmlDeviceGetHandleByUUID</c> + <c>nvmlDeviceGetMemoryInfo</c>. NVML ships with the NVIDIA driver
/// (<c>libnvidia-ml.so.1</c>, <c>nvml.dll</c>); it is loaded on first use and stays loaded. Every call is optional: without NVML the
/// figures are unknown. <see cref="ProcessMemoryOf"/> adds <c>nvmlDeviceGetComputeRunningProcesses_v3</c> for one process's share.
/// </summary>
internal static unsafe class NvmlApi
{
    private static readonly Lock s_gate = new();
    private static bool s_tried;
    private static delegate* unmanaged<byte*, nint*, int> s_handleByUuid;
    private static delegate* unmanaged<nint, NvmlMemory*, int> s_memoryInfo;
    private static delegate* unmanaged<nint, uint*, NvmlProcessInfo*, int> s_computeProcesses;

    /// <summary>
    /// The GPU's total, free and used memory (every process; NVML ignores <c>CUDA_VISIBLE_DEVICES</c>, so the GPU is found by its UUID),
    /// or null when NVML or the GPU is not available.
    /// </summary>
    /// <param name="uuid">The GPU's UUID as <see cref="Guid.ToString()"/> prints it (the bytes in nvidia-smi's order).</param>
    public static (long Total, long Free, long Used)? MemoryOf(Guid uuid)
    {
        if (!EnsureLoaded())
        {
            return null;
        }

        byte[] text = Encoding.ASCII.GetBytes("GPU-" + uuid.ToString("D") + "\0");
        nint device;
        NvmlMemory memory;
        fixed (byte* p = text)
        {
            if (s_handleByUuid(p, &device) != 0)
            {
                return null;
            }
        }

        if (s_memoryInfo(device, &memory) != 0)
        {
            return null;
        }

        return ((long)memory.Total, (long)memory.Free, (long)memory.Used);
    }

    /// <summary>
    /// The GPU memory NVML counts for process <paramref name="processId"/> on the GPU (its context and allocations;
    /// <c>nvmlDeviceGetComputeRunningProcesses_v3</c>), 0 when the process has no context there, or null when NVML, the GPU or the
    /// per-process figure is not available (older drivers, WDDM). Tests use it to measure their own process while other processes share
    /// the GPU (#1872).
    /// </summary>
    /// <param name="uuid">The GPU's UUID as <see cref="Guid.ToString()"/> prints it (the bytes in nvidia-smi's order).</param>
    /// <param name="processId">The process id as NVML reports it (the host's id; equal to <see cref="Environment.ProcessId"/> outside
    /// a separate PID namespace).</param>
    public static long? ProcessMemoryOf(Guid uuid, int processId)
    {
        if (ComputeProcesses(uuid) is not { } infos)
        {
            return null;
        }

        long used = 0;
        foreach (var info in infos)
        {
            if (info.Pid != (uint)processId)
            {
                continue;
            }

            if (info.UsedGpuMemory == NvmlValueNotAvailable)
            {
                return null;
            }

            used += (long)info.UsedGpuMemory;
        }

        return used;
    }

    /// <summary>
    /// The ids of the processes with a compute context on the GPU (<c>nvmlDeviceGetComputeRunningProcesses_v3</c>, host ids), or null when
    /// NVML or the GPU is not available. Tests use it to tell whether another process shares the GPU (#2157).
    /// </summary>
    /// <param name="uuid">The GPU's UUID as <see cref="Guid.ToString()"/> prints it (the bytes in nvidia-smi's order).</param>
    public static uint[]? ComputeProcessIds(Guid uuid) => ComputeProcesses(uuid)?.Select(info => info.Pid).ToArray();

    /// <summary>The GPU's compute processes, or null when NVML, the GPU or the process list is not available.</summary>
    private static NvmlProcessInfo[]? ComputeProcesses(Guid uuid)
    {
        if (!EnsureLoaded() || s_computeProcesses == null)
        {
            return null;
        }

        byte[] text = Encoding.ASCII.GetBytes("GPU-" + uuid.ToString("D") + "\0");
        nint device;
        fixed (byte* p = text)
        {
            if (s_handleByUuid(p, &device) != 0)
            {
                return null;
            }
        }

        for (uint capacity = 64; capacity <= 4096; capacity *= 4)
        {
            var infos = new NvmlProcessInfo[capacity];
            uint count = capacity;
            int result;
            fixed (NvmlProcessInfo* p = infos)
            {
                result = s_computeProcesses(device, &count, p);
            }

            if (result == NvmlErrorInsufficientSize)
            {
                continue;
            }

            return result == 0 ? infos[..(int)count] : null;
        }

        return null;
    }

    private const int NvmlErrorInsufficientSize = 7;
    private const ulong NvmlValueNotAvailable = ulong.MaxValue;

    private static bool EnsureLoaded()
    {
        lock (s_gate)
        {
            if (s_tried)
            {
                return s_memoryInfo != null;
            }

            s_tried = true;
            string[] names = OperatingSystem.IsWindows() ? ["nvml.dll"] : ["libnvidia-ml.so.1", "libnvidia-ml.so"];
            foreach (string name in names)
            {
                if (!NativeLibrary.TryLoad(name, out nint library))
                {
                    continue;
                }

                if (!NativeLibrary.TryGetExport(library, "nvmlInit_v2", out nint init)
                    || !NativeLibrary.TryGetExport(library, "nvmlDeviceGetHandleByUUID", out nint byUuid)
                    || !NativeLibrary.TryGetExport(library, "nvmlDeviceGetMemoryInfo", out nint memoryInfo))
                {
                    continue;
                }

                if (((delegate* unmanaged<int>)init)() != 0)
                {
                    continue;
                }

                s_handleByUuid = (delegate* unmanaged<byte*, nint*, int>)byUuid;
                s_memoryInfo = (delegate* unmanaged<nint, NvmlMemory*, int>)memoryInfo;
                if (NativeLibrary.TryGetExport(library, "nvmlDeviceGetComputeRunningProcesses_v3", out nint processes))
                {
                    s_computeProcesses = (delegate* unmanaged<nint, uint*, NvmlProcessInfo*, int>)processes;
                }

                return true;
            }

            return false;
        }
    }

    /// <summary><c>nvmlMemory_t</c>.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct NvmlMemory
    {
        public ulong Total;
        public ulong Free;
        public ulong Used;
    }

    /// <summary><c>nvmlProcessInfo_t</c> (v2 / v3 layout).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct NvmlProcessInfo
    {
        public uint Pid;
        public ulong UsedGpuMemory;
        public uint GpuInstanceId;
        public uint ComputeInstanceId;
    }
}
