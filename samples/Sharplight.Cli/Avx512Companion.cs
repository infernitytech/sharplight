using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cli;

/// <summary>
/// Hands the process to the AVX-512 build of the CLI when one ships next to this executable (docs/native-aot.md, "AVX-512 companion").
/// ILC can't put AVX-512 code behind a run-time check in an x86-64-v3 image, so a NativeAOT download carries two executables:
/// <c>sharplight</c> (x86-64-v3) and <c>sharplight-avx512</c> (x86-64-v4). At startup the v3 one checks that the CPU and the OS support
/// what an x86-64-v4 image needs and then replaces itself with the v4 one (Linux: <c>execv</c>, same process id, arguments and
/// environment) or runs it as a child with the same console and returns its exit code (Windows).
/// <c>SHARPLIGHT_AOT_COMPANION=0</c> stays in this executable; <c>=force</c> skips the host check (tests).
/// </summary>
internal static partial class Avx512Companion
{
    /// <summary>The environment switch: <c>0</c> / <c>off</c> disables the hand-over, <c>force</c> skips the host check.</summary>
    public const string EnvironmentVariable = "SHARPLIGHT_AOT_COMPANION";

    /// <summary>File name of the x86-64-v4 executable, without the platform's extension.</summary>
    public const string ExecutableName = "sharplight-avx512";

    /// <summary>
    /// Runs the companion if this process should. Returns its exit code (Windows), never returns when <c>execv</c> succeeds (Unix) and
    /// returns null when this executable carries on: JIT builds, builds that already have AVX-512, hosts without it, no companion file.
    /// </summary>
    public static int? TryRun(string[] args)
    {
        // Under the JIT, and in a NativeAOT image compiled with AVX-512, this process already uses the host's best tier.
        if (RuntimeFeature.IsDynamicCodeSupported || RuntimeInformation.ProcessArchitecture != Architecture.X64 || Avx512F.IsSupported)
        {
            return null;
        }

        var mode = Environment.GetEnvironmentVariable(EnvironmentVariable)?.Trim();
        if (mode is "0" || string.Equals(mode, "off", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        var force = string.Equals(mode, "force", StringComparison.OrdinalIgnoreCase);
        var self = Environment.ProcessPath;
        if (self is null)
        {
            return null;
        }

        var companion = Path.Combine(Path.GetDirectoryName(self) ?? ".", ExecutableName + (OperatingSystem.IsWindows() ? ".exe" : ""));
        if (!File.Exists(companion) || !(force || HostRunsX86_64V4()))
        {
            return null;
        }

        if (OperatingSystem.IsWindows())
        {
            return RunChild(companion, args);
        }

        Exec(companion, args);
        return null;
    }

    /// <summary>
    /// Whether an x86-64-v4 image starts here: AVX-512 F / BW / CD / DQ / VL in the CPU, their register state enabled by the OS, and
    /// not switched off for .NET (<c>DOTNET_EnableAVX512*=0</c>, which the v4 image's startup check would refuse).
    /// </summary>
    internal static bool HostRunsX86_64V4()
    {
        if (!X86Base.IsSupported || IsDisabledForDotnet("DOTNET_EnableAVX512F") || IsDisabledForDotnet("DOTNET_EnableAVX512")
            || IsDisabledForDotnet("DOTNET_EnableAVX2") || IsDisabledForDotnet("DOTNET_EnableHWIntrinsic"))
        {
            return false;
        }

        if (!CpuHasAvx512ForV4())
        {
            return false;
        }

        if (OperatingSystem.IsLinux())
        {
            // The kernel clears the avx512 flags when it doesn't save the ZMM / opmask state (XCR0), so these are the OS-enabled sets.
            return LinuxCpuFlagsHave(ReadLinuxCpuFlags(), "avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl");
        }

        if (OperatingSystem.IsWindows())
        {
            // True only when the CPU has AVX-512 F and Windows has enabled its state; the other subsets come with it (CPUID above).
            return IsProcessorFeaturePresent(PF_AVX512F_INSTRUCTIONS_AVAILABLE);
        }

        return false;
    }

    /// <summary>CPUID leaf 7: AVX-512 F (EBX 16), DQ (17), CD (28), BW (30), VL (31).</summary>
    private static bool CpuHasAvx512ForV4()
    {
        var (maxLeaf, _, _, _) = X86Base.CpuId(0, 0);
        if (maxLeaf < 7)
        {
            return false;
        }

        var (_, ebx, _, _) = X86Base.CpuId(7, 0);
        const uint required = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
        return ((uint)ebx & required) == required;
    }

    private static bool IsDisabledForDotnet(string name) => Environment.GetEnvironmentVariable(name)?.Trim() == "0";

    /// <summary>The flags of the first processor in <c>/proc/cpuinfo</c>, or null.</summary>
    private static string? ReadLinuxCpuFlags()
    {
        try
        {
            foreach (var line in File.ReadLines("/proc/cpuinfo"))
            {
                if (line.StartsWith("flags", StringComparison.Ordinal) && line.IndexOf(':') is var colon and > 0)
                {
                    return line[(colon + 1)..];
                }
            }
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }

        return null;
    }

    /// <summary>Whether a <c>/proc/cpuinfo</c> flags line lists every one of <paramref name="required"/>.</summary>
    internal static bool LinuxCpuFlagsHave(string? flags, params string[] required)
    {
        if (flags is null)
        {
            return false;
        }

        // A char[] separator: Split(' ', '\t', options) binds to Split(char, int count, options) and stops after 9 flags.
        var present = new HashSet<string>(flags.Split([' ', '\t'], StringSplitOptions.RemoveEmptyEntries), StringComparer.Ordinal);
        return required.All(present.Contains);
    }

    /// <summary>Replaces this process with <paramref name="path"/> (argv[0] = its path). Returns only when <c>execv</c> failed.</summary>
    private static unsafe void Exec(string path, string[] args)
    {
        if (!NativeLibrary.TryGetExport(NativeLibrary.GetMainProgramHandle(), "execv", out var execv))
        {
            return;
        }

        var strings = new IntPtr[args.Length + 1];
        var argv = new IntPtr[args.Length + 2];
        try
        {
            strings[0] = Marshal.StringToCoTaskMemUTF8(path);
            for (var i = 0; i < args.Length; i++)
            {
                strings[i + 1] = Marshal.StringToCoTaskMemUTF8(args[i]);
            }

            strings.CopyTo(argv, 0);
            fixed (IntPtr* p = argv)
            {
                ((delegate* unmanaged<IntPtr, IntPtr*, int>)execv)(strings[0], p);
            }

            Console.Error.WriteLine($"sharplight: could not start {path} (errno {Marshal.GetLastSystemError()}); running the x86-64-v3 build.");
        }
        finally
        {
            foreach (var s in strings)
            {
                Marshal.FreeCoTaskMem(s);
            }
        }
    }

    /// <summary>Runs <paramref name="path"/> with this console and returns its exit code; Ctrl+C reaches the child, this process waits.</summary>
    private static int? RunChild(string path, string[] args)
    {
        var start = new ProcessStartInfo(path) { UseShellExecute = false };
        foreach (var arg in args)
        {
            start.ArgumentList.Add(arg);
        }

        // Every process of the console gets Ctrl+C / Ctrl+Break: the child handles it, this one waits for the child's exit code.
        static void Ignore(object? sender, ConsoleCancelEventArgs e) => e.Cancel = true;
        Console.CancelKeyPress += Ignore;
        try
        {
            using var child = Process.Start(start);
            if (child is null)
            {
                return null;
            }

            child.WaitForExit();
            return child.ExitCode;
        }
        catch (System.ComponentModel.Win32Exception e)
        {
            Console.Error.WriteLine($"sharplight: could not start {path} ({e.Message}); running the x86-64-v3 build.");
            return null;
        }
        finally
        {
            Console.CancelKeyPress -= Ignore;
        }
    }

    private const int PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41;

    [LibraryImport("kernel32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool IsProcessorFeaturePresent(int feature);
}
