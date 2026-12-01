using System.Reflection;
using System.Runtime.InteropServices;
using SlangShaderSharp;

namespace Sharplight.Native;

/// <summary>
/// Finds the native libraries shipped next to this one (Slang). The runtime looks for them in <see cref="AppContext.BaseDirectory"/>,
/// which in a shared library is the folder of the host's executable.
/// </summary>
internal static unsafe partial class NativeLibraries
{
    private const uint FromAddress = 4;
    private const uint UnchangedReferenceCount = 2;

    private static readonly Lazy<string?> s_directory = new(FindDirectory);
    private static readonly Lock s_lock = new();
    private static bool s_registered;

    /// <summary>The folder of this library, or null when the system does not tell.</summary>
    public static string? Directory => s_directory.Value;

    /// <summary>Makes the runtime look in <see cref="Directory"/> first. Once per process.</summary>
    public static void Register()
    {
        lock (s_lock)
        {
            if (!s_registered)
            {
                NativeLibrary.SetDllImportResolver(typeof(Slang).Assembly, Resolve);
                s_registered = true;
            }
        }
    }

    private static nint Resolve(string name, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (Directory is { } directory)
        {
            foreach (var fileName in FileNames(name))
            {
                if (NativeLibrary.TryLoad(Path.Combine(directory, fileName), out nint handle))
                {
                    return handle;
                }
            }
        }

        // 0: the runtime's own search.
        return 0;
    }

    private static string[] FileNames(string name)
        => OperatingSystem.IsWindows() ? [name, name + ".dll"]
            : OperatingSystem.IsMacOS() ? [name, $"lib{name}.dylib"]
            : [name, $"lib{name}.so"];

    private static string? FindDirectory()
    {
        try
        {
            delegate* unmanaged[Cdecl]<uint> address = &Exports.AbiVersion;
            return Path.GetDirectoryName(OperatingSystem.IsWindows() ? WindowsModule(address) : UnixModule(address));
        }
        catch (Exception error) when (error is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    private static string? UnixModule(void* address)
    {
        DlInfo info;
        return DlAddr(address, &info) == 0 || info.FileName == null ? null : Path.GetFullPath(Marshal.PtrToStringUTF8((nint)info.FileName)!);
    }

    private static string? WindowsModule(void* address)
    {
        nint module;
        if (GetModuleHandleEx(FromAddress | UnchangedReferenceCount, address, &module) == 0)
        {
            return null;
        }

        var path = new char[short.MaxValue];
        fixed (char* p = path)
        {
            uint length = GetModuleFileName(module, p, (uint)path.Length);
            return length == 0 ? null : new string(path, 0, (int)length);
        }
    }

    [LibraryImport("libc", EntryPoint = "dladdr")]
    private static partial int DlAddr(void* address, DlInfo* info);

    [LibraryImport("kernel32", EntryPoint = "GetModuleHandleExW")]
    private static partial int GetModuleHandleEx(uint flags, void* address, nint* module);

    [LibraryImport("kernel32", EntryPoint = "GetModuleFileNameW")]
    private static partial uint GetModuleFileName(nint module, char* fileName, uint size);

    /// <summary><c>Dl_info</c>.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct DlInfo
    {
        public byte* FileName;
        public void* Base;
        public byte* SymbolName;
        public void* SymbolAddress;
    }
}
