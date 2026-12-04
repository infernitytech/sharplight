using System.Reflection;
using System.Runtime.InteropServices;
using SlangShaderSharp;

namespace Sharplight.Native;

/// <summary>
/// Finds the native libraries shipped next to this one (Slang; NVRTC in the linux-x64 / win-x64 packages). The runtime looks for them in
/// <see cref="AppContext.BaseDirectory"/>, which in a shared library is the folder of the host's executable.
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
                // Slang's bindings and Sharplight.Shaders (its own imports of slang-compiler) look it up.
                NativeLibrary.SetDllImportResolver(typeof(Slang).Assembly, Resolve);
                NativeLibrary.SetDllImportResolver(typeof(Shaders.CompiledKernel).Assembly, Resolve);
                s_registered = true;
            }
        }
    }

    /// <summary>A log line: the folder of this library and whether Slang lies next to it (the smoke test of a package checks it).</summary>
    public static string Describe()
    {
        if (Directory is not { } directory)
        {
            return "Sharplight library folder: unknown; Slang is looked up by the system's search";
        }

        bool slang = File.Exists(Path.Combine(directory, FileNames("slang-compiler")[1]));
        string text = $"Sharplight library folder: {directory}; Slang next to it: {(slang ? "yes" : "no")}";
#if NATIVE_CUDA
        text += $"; NVRTC next to it: {(HasNvrtc(directory) ? "yes" : "no")}";
#endif
        return text;
    }

#if NATIVE_CUDA
    /// <summary>
    /// The folder the CUDA provider takes NVRTC and the floating-point headers from (<c>CudaProviderOptions.RuntimeDirectory</c>): this
    /// library's when NVRTC lies next to it and <c>SHARPLIGHT_CUDA_RUNTIME_DIR</c> names no other one, else null (the provider's own
    /// search: that variable, then the host's folder).
    /// </summary>
    public static string? CudaRuntimeDirectory
        => string.IsNullOrEmpty(Environment.GetEnvironmentVariable("SHARPLIGHT_CUDA_RUNTIME_DIR")) && Directory is { } directory && HasNvrtc(directory)
            ? directory
            : null;

    /// <summary>Whether NVRTC of a supported major version lies in <paramref name="directory"/> (the names of <c>CudaLibraries</c>).</summary>
    private static bool HasNvrtc(string directory)
        => (OperatingSystem.IsWindows() ? (string[])["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"] : ["libnvrtc.so.13", "libnvrtc.so.12"])
            .Any(name => File.Exists(Path.Combine(directory, name)));
#endif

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
        int found;
        try
        {
            found = DlAddr(address, &info);
        }
        catch (EntryPointNotFoundException)
        {
            // glibc before 2.34 has dladdr in libdl only.
            found = DlAddrLibdl(address, &info);
        }

        return found == 0 || info.FileName == null ? null : Path.GetFullPath(Marshal.PtrToStringUTF8((nint)info.FileName)!);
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

    [LibraryImport("libdl.so.2", EntryPoint = "dladdr")]
    private static partial int DlAddrLibdl(void* address, DlInfo* info);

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
