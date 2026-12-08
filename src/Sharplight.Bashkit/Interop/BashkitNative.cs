using System.Reflection;
using System.Runtime.InteropServices;

namespace Sharplight.Bashkit.Interop;

/// <summary>
/// P/Invoke declarations of bashkit's stable C ABI v1 (<c>include/bashkit.h</c> of the <c>bashkit-capi</c> release archives).
/// Handles are opaque pointers; every owned object has a matching free function.
/// </summary>
internal static unsafe partial class BashkitNative
{
    public const string Library = "bashkit";
    public const uint AbiVersion1 = 1;
    public const uint ResultStdoutTruncated = 1u << 0;
    public const uint ResultStderrTruncated = 1u << 1;

    static BashkitNative() => NativeLibrary.SetDllImportResolver(typeof(BashkitNative).Assembly, Resolve);

    private static IntPtr Resolve(string name, Assembly assembly, DllImportSearchPath? searchPath) =>
        name == Library ? BashkitLibrary.Load(assembly, searchPath) : IntPtr.Zero;

    [LibraryImport(Library, EntryPoint = "bashkit_abi_version")]
    public static partial uint AbiVersion();

    [LibraryImport(Library, EntryPoint = "bashkit_version")]
    public static partial BashkitBytes Version();

    [LibraryImport(Library, EntryPoint = "bashkit_capabilities_json")]
    public static partial BashkitBytes CapabilitiesJson();

    [LibraryImport(Library, EntryPoint = "bashkit_create_default")]
    public static partial BashkitStatus CreateDefault(out IntPtr bash, out IntPtr error);

    [LibraryImport(Library, EntryPoint = "bashkit_create_json")]
    public static partial BashkitStatus CreateJson(BashkitBytes configJson, out IntPtr bash, out IntPtr error);

    [LibraryImport(Library, EntryPoint = "bashkit_free")]
    public static partial void Free(IntPtr bash);

    [LibraryImport(Library, EntryPoint = "bashkit_execute")]
    public static partial BashkitStatus Execute(IntPtr bash, BashkitBytes script, out IntPtr result, out IntPtr error);

    [LibraryImport(Library, EntryPoint = "bashkit_execute_streaming")]
    public static partial BashkitStatus ExecuteStreaming(IntPtr bash, BashkitBytes script, nuint captureLimit,
        delegate* unmanaged[Cdecl]<IntPtr, uint, BashkitBytes, uint> callback, IntPtr context, out IntPtr result, out IntPtr error);

    [LibraryImport(Library, EntryPoint = "bashkit_cancel")]
    public static partial BashkitStatus Cancel(IntPtr bash);

    [LibraryImport(Library, EntryPoint = "bashkit_clear_cancel")]
    public static partial BashkitStatus ClearCancel(IntPtr bash);

    [LibraryImport(Library, EntryPoint = "bashkit_result_exit_code")]
    public static partial int ResultExitCode(IntPtr result);

    [LibraryImport(Library, EntryPoint = "bashkit_result_stdout")]
    public static partial BashkitBytes ResultStdout(IntPtr result);

    [LibraryImport(Library, EntryPoint = "bashkit_result_stderr")]
    public static partial BashkitBytes ResultStderr(IntPtr result);

    [LibraryImport(Library, EntryPoint = "bashkit_result_flags")]
    public static partial uint ResultFlags(IntPtr result);

    [LibraryImport(Library, EntryPoint = "bashkit_result_final_env_json")]
    public static partial BashkitBytes ResultFinalEnvJson(IntPtr result);

    [LibraryImport(Library, EntryPoint = "bashkit_result_free")]
    public static partial void ResultFree(IntPtr result);

    [LibraryImport(Library, EntryPoint = "bashkit_write_file")]
    public static partial BashkitStatus WriteFile(IntPtr bash, BashkitBytes path, BashkitBytes content, out IntPtr error);

    [LibraryImport(Library, EntryPoint = "bashkit_read_file")]
    public static partial BashkitStatus ReadFile(IntPtr bash, BashkitBytes path, out IntPtr buffer, out IntPtr error);

    [LibraryImport(Library, EntryPoint = "bashkit_mkdir")]
    public static partial BashkitStatus Mkdir(IntPtr bash, BashkitBytes path, uint recursive, out IntPtr error);

    [LibraryImport(Library, EntryPoint = "bashkit_remove")]
    public static partial BashkitStatus Remove(IntPtr bash, BashkitBytes path, uint recursive, out IntPtr error);

    [LibraryImport(Library, EntryPoint = "bashkit_mount")]
    public static partial BashkitStatus Mount(IntPtr bash, BashkitBytes vfsPath, BashkitBytes hostRoot, uint writable, out IntPtr error);

    [LibraryImport(Library, EntryPoint = "bashkit_unmount")]
    public static partial BashkitStatus Unmount(IntPtr bash, BashkitBytes vfsPath, out IntPtr error);

    [LibraryImport(Library, EntryPoint = "bashkit_buffer_bytes")]
    public static partial BashkitBytes BufferBytes(IntPtr buffer);

    [LibraryImport(Library, EntryPoint = "bashkit_buffer_free")]
    public static partial void BufferFree(IntPtr buffer);

    [LibraryImport(Library, EntryPoint = "bashkit_error_code")]
    public static partial uint ErrorCode(IntPtr error);

    [LibraryImport(Library, EntryPoint = "bashkit_error_message")]
    public static partial BashkitBytes ErrorMessage(IntPtr error);

    [LibraryImport(Library, EntryPoint = "bashkit_error_free")]
    public static partial void ErrorFree(IntPtr error);
}
