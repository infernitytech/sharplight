namespace Sharplight.Hip.Interop;

/// <summary>The <c>hipDeviceAttribute_t</c> values the provider reads (ROCm 6 and 7).</summary>
internal enum HipDeviceAttribute
{
    /// <summary>Peak clock in kHz.</summary>
    ClockRate = 5,
    /// <summary>1 for an APU (memory shared with the host).</summary>
    Integrated = 16,
    /// <summary>L2 cache bytes.</summary>
    L2CacheSize = 19,
    /// <summary>Threads per block.</summary>
    MaxThreadsPerBlock = 56,
    /// <summary>Resident threads per compute unit.</summary>
    MaxThreadsPerMultiProcessor = 57,
    /// <summary>Compute units.</summary>
    MultiprocessorCount = 63,
    /// <summary>LDS bytes per block.</summary>
    MaxSharedMemoryPerBlock = 74,
    /// <summary>Wavefront size (32 on RDNA, 64 on GCN / CDNA).</summary>
    WarpSize = 87,
}
