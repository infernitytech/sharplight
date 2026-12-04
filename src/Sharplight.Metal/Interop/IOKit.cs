using System.Runtime.InteropServices;

namespace Sharplight.Metal.Interop;

/// <summary>
/// The few IOKit / CoreFoundation functions the provider calls: integer properties of the GPU's IORegistry entry (the
/// <c>gpu-core-count</c> of the Apple GPUs, which Metal does not report). Only callable on macOS.
/// </summary>
internal static unsafe partial class IOKit
{
    private const string IOKitLibrary = "/System/Library/Frameworks/IOKit.framework/IOKit";
    private const string CoreFoundationLibrary = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation";

    /// <summary><c>kCFStringEncodingUTF8</c>.</summary>
    private const uint Utf8Encoding = 0x08000100;

    /// <summary><c>kCFNumberSInt64Type</c>.</summary>
    private const int SInt64Type = 4;

    [LibraryImport(IOKitLibrary, EntryPoint = "IORegistryEntryIDMatching")]
    private static partial nint RegistryEntryIdMatching(ulong entryId);

    [LibraryImport(IOKitLibrary, EntryPoint = "IOServiceGetMatchingService")]
    private static partial uint ServiceGetMatchingService(uint mainPort, nint matching);

    [LibraryImport(IOKitLibrary, EntryPoint = "IORegistryEntryCreateCFProperty")]
    private static partial nint RegistryEntryCreateCFProperty(uint entry, nint key, nint allocator, uint options);

    [LibraryImport(IOKitLibrary, EntryPoint = "IOObjectRelease")]
    private static partial int ObjectRelease(uint obj);

    [LibraryImport(CoreFoundationLibrary, EntryPoint = "CFStringCreateWithCString", StringMarshalling = StringMarshalling.Utf8)]
    private static partial nint StringCreate(nint allocator, string value, uint encoding);

    [LibraryImport(CoreFoundationLibrary, EntryPoint = "CFGetTypeID")]
    private static partial nuint GetTypeId(nint obj);

    [LibraryImport(CoreFoundationLibrary, EntryPoint = "CFNumberGetTypeID")]
    private static partial nuint NumberTypeId();

    [LibraryImport(CoreFoundationLibrary, EntryPoint = "CFNumberGetValue")]
    [return: MarshalAs(UnmanagedType.U1)]
    private static partial bool NumberGetValue(nint number, int type, long* value);

    [LibraryImport(CoreFoundationLibrary, EntryPoint = "CFRelease")]
    private static partial void Release(nint obj);

    /// <summary>
    /// The integer property <paramref name="key"/> of the IORegistry entry with id <paramref name="entryId"/> (a Metal device's
    /// <c>registryID</c>), or null when the entry or the property does not exist or is not a number.
    /// </summary>
    internal static long? RegistryNumber(ulong entryId, string key)
    {
        // IOServiceGetMatchingService consumes the matching dictionary.
        nint matching = RegistryEntryIdMatching(entryId);
        if (matching == 0)
        {
            return null;
        }

        uint entry = ServiceGetMatchingService(0, matching);
        if (entry == 0)
        {
            return null;
        }

        nint name = StringCreate(0, key, Utf8Encoding);
        try
        {
            if (name == 0)
            {
                return null;
            }

            nint property = RegistryEntryCreateCFProperty(entry, name, 0, 0);
            if (property == 0)
            {
                return null;
            }

            try
            {
                long value;
                return GetTypeId(property) == NumberTypeId() && NumberGetValue(property, SInt64Type, &value) ? value : null;
            }
            finally
            {
                Release(property);
            }
        }
        finally
        {
            if (name != 0)
            {
                Release(name);
            }

            _ = ObjectRelease(entry);
        }
    }
}
