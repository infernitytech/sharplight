using System.Runtime.InteropServices;
using System.Text;

namespace Sharplight.Metal.Interop;

/// <summary>The C functions of <c>libSystem</c> the provider calls (libdispatch data objects, <c>sysctlbyname</c>, <c>confstr</c>). Only callable on macOS.</summary>
internal static unsafe partial class LibSystem
{
    private const string Library = "/usr/lib/libSystem.B.dylib";

    /// <summary>
    /// <c>dispatch_data_create(buffer, size, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT)</c>: a dispatch data object holding a copy of the
    /// bytes (the default destructor makes libdispatch copy them). Release it with <see cref="DispatchRelease"/>.
    /// </summary>
    [LibraryImport(Library, EntryPoint = "dispatch_data_create")]
    internal static partial nint DispatchDataCreate(void* buffer, nuint size, nint queue, nint destructor);

    /// <summary><c>dispatch_release(object)</c>.</summary>
    [LibraryImport(Library, EntryPoint = "dispatch_release")]
    internal static partial void DispatchRelease(nint dispatchObject);

    [LibraryImport(Library, EntryPoint = "confstr")]
    private static partial nuint Confstr(int name, byte* buffer, nuint length);

    /// <summary><c>_CS_DARWIN_USER_CACHE_DIR</c>: the per-user cache folder under <c>/var/folders</c>.</summary>
    internal const int DarwinUserCacheDir = 65538;

    /// <summary>The string value of the <c>confstr</c> variable <paramref name="name"/>, or null when it cannot be read.</summary>
    internal static string? ConfString(int name)
    {
        nuint length = Confstr(name, null, 0);
        if (length == 0)
        {
            return null;
        }

        var buffer = new byte[(int)length];
        fixed (byte* p = buffer)
        {
            if (Confstr(name, p, length) == 0)
            {
                return null;
            }
        }

        return Encoding.UTF8.GetString(buffer).TrimEnd('\0');
    }

    [LibraryImport(Library, EntryPoint = "sysctlbyname", StringMarshalling = StringMarshalling.Utf8)]
    private static partial int SysctlByName(string name, byte* value, nuint* length, void* newValue, nuint newLength);

    /// <summary>A dispatch data object with a copy of <paramref name="data"/> (released by the caller with <see cref="DispatchRelease"/>).</summary>
    internal static nint DispatchData(ReadOnlySpan<byte> data)
    {
        fixed (byte* p = data)
        {
            return DispatchDataCreate(p, (nuint)data.Length, 0, 0);
        }
    }

    /// <summary>The string value of the sysctl <paramref name="name"/> (e.g. <c>kern.osversion</c>), or null when it cannot be read.</summary>
    internal static string? SysctlString(string name)
    {
        nuint length = 0;
        if (SysctlByName(name, null, &length, null, 0) != 0 || length == 0)
        {
            return null;
        }

        var buffer = new byte[(int)length];
        fixed (byte* p = buffer)
        {
            if (SysctlByName(name, p, &length, null, 0) != 0)
            {
                return null;
            }
        }

        return Encoding.UTF8.GetString(buffer, 0, (int)length).TrimEnd('\0');
    }
}
