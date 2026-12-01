using System.Runtime.InteropServices;
using System.Text;

namespace Sharplight.Cuda.Interop;

/// <summary>
/// The few NVML calls that read a GPU's free memory without a CUDA context (a context costs ~0.3-0.5 GB of the GPU's memory and
/// seconds to create): <c>nvmlDeviceGetHandleByUUID</c> + <c>nvmlDeviceGetMemoryInfo</c>. NVML ships with the NVIDIA driver
/// (<c>libnvidia-ml.so.1</c>, <c>nvml.dll</c>); it is loaded on first use and stays loaded. Every call is optional: without NVML the
/// figures are unknown.
/// </summary>
internal static unsafe class NvmlApi
{
    private static readonly Lock s_gate = new();
    private static bool s_tried;
    private static delegate* unmanaged<byte*, nint*, int> s_handleByUuid;
    private static delegate* unmanaged<nint, NvmlMemory*, int> s_memoryInfo;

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
}
