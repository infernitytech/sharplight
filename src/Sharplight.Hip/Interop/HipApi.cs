using System.Runtime.InteropServices;

namespace Sharplight.Hip.Interop;

/// <summary>
/// The HIP runtime (<c>libamdhip64</c>, installed with ROCm / the HIP SDK), as far as the provider uses it so far: initialization,
/// versions and the device list. <see cref="HipLibraries.EnsureResolver"/> must run before the first call. Every function returns a
/// <c>hipError_t</c> (<see cref="Check"/>).
/// </summary>
internal static unsafe partial class HipApi
{
    /// <summary><c>hipErrorNoDevice</c>: no GPU (or no permission to open <c>/dev/kfd</c>).</summary>
    public const int ErrorNoDevice = 100;

    /// <summary>
    /// Size of <c>hipDeviceProp_tR0600</c> (ROCm 6 and 7) is 1,472 bytes; the buffer passed to
    /// <see cref="hipGetDevicePropertiesR0600"/> is larger so a later runtime's additions cannot overrun it.
    /// </summary>
    public const int DevicePropertiesBufferBytes = 4096;

    /// <summary>Byte offset of <c>gcnArchName</c> (char[256], e.g. <c>gfx1100</c> or <c>gfx90a:sramecc+:xnack-</c>) in <c>hipDeviceProp_tR0600</c>.</summary>
    public const int GcnArchNameOffset = 1160;

    [LibraryImport(HipLibraries.Runtime)]
    public static partial int hipInit(uint flags);

    [LibraryImport(HipLibraries.Runtime)]
    public static partial int hipDriverGetVersion(int* version);

    [LibraryImport(HipLibraries.Runtime)]
    public static partial int hipRuntimeGetVersion(int* version);

    [LibraryImport(HipLibraries.Runtime)]
    public static partial byte* hipGetErrorString(int error);

    [LibraryImport(HipLibraries.Runtime)]
    public static partial int hipGetDeviceCount(int* count);

    [LibraryImport(HipLibraries.Runtime)]
    public static partial int hipDeviceGetName(byte* name, int length, int device);

    [LibraryImport(HipLibraries.Runtime)]
    public static partial int hipDeviceTotalMem(nuint* bytes, int device);

    [LibraryImport(HipLibraries.Runtime)]
    public static partial int hipDeviceGetAttribute(int* value, HipDeviceAttribute attribute, int device);

    [LibraryImport(HipLibraries.Runtime)]
    public static partial int hipDeviceGetPCIBusId(byte* id, int length, int device);

    [LibraryImport(HipLibraries.Runtime)]
    public static partial int hipDeviceGetUuid(byte* uuid, int device);

    [LibraryImport(HipLibraries.Runtime)]
    public static partial int hipGetDevicePropertiesR0600(byte* properties, int device);

    /// <summary>Throws a <see cref="HipException"/> for a failed call.</summary>
    /// <param name="error">The <c>hipError_t</c> of the call.</param>
    /// <param name="what">The call, for the message.</param>
    public static void Check(int error, string what)
    {
        if (error != 0)
        {
            throw new HipException(error, $"{what} failed: {Marshal.PtrToStringUTF8((nint)hipGetErrorString(error))} ({error})");
        }
    }
}
