using System.Runtime.InteropServices;

namespace Sharplight.Hip.Interop;

/// <summary>
/// The HIP runtime compiler (hiprtc: HIP C++ to an AMD GPU code object), installed with ROCm / the HIP SDK; it needs no GPU.
/// <see cref="HipLibraries.EnsureResolver"/> must run before the first call. Functions return a <c>hiprtcResult</c> (0 = success).
/// </summary>
internal static unsafe partial class HiprtcApi
{
    [LibraryImport(HipLibraries.Rtc)]
    public static partial int hiprtcVersion(int* major, int* minor);

    [LibraryImport(HipLibraries.Rtc)]
    public static partial byte* hiprtcGetErrorString(int result);

    [LibraryImport(HipLibraries.Rtc)]
    public static partial int hiprtcCreateProgram(nint* program, byte* source, byte* name, int headerCount, byte** headers, byte** includeNames);

    [LibraryImport(HipLibraries.Rtc)]
    public static partial int hiprtcCompileProgram(nint program, int optionCount, byte** options);

    [LibraryImport(HipLibraries.Rtc)]
    public static partial int hiprtcDestroyProgram(nint* program);

    [LibraryImport(HipLibraries.Rtc)]
    public static partial int hiprtcGetProgramLogSize(nint program, nuint* size);

    [LibraryImport(HipLibraries.Rtc)]
    public static partial int hiprtcGetProgramLog(nint program, byte* log);

    [LibraryImport(HipLibraries.Rtc)]
    public static partial int hiprtcGetCodeSize(nint program, nuint* size);

    [LibraryImport(HipLibraries.Rtc)]
    public static partial int hiprtcGetCode(nint program, byte* code);

    /// <summary>Throws a <see cref="HipException"/> for a failed call.</summary>
    /// <param name="result">The <c>hiprtcResult</c> of the call.</param>
    /// <param name="what">The call, for the message.</param>
    public static void Check(int result, string what)
    {
        if (result != 0)
        {
            throw new HipException(result, $"hiprtc {what} failed: {Marshal.PtrToStringUTF8((nint)hiprtcGetErrorString(result))} ({result})");
        }
    }
}
