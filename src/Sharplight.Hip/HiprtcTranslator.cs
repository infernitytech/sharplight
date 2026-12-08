using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using Sharplight.Hip.Interop;
using Sharplight.Shaders;

namespace Sharplight.Hip;

/// <summary>
/// Compiles the CUDA C++ Slang generates into an AMD GPU code object for one architecture (<c>gfx1100</c>, ...) with hiprtc, the code of
/// the HIP provider. Slang's CUDA prelude is replaced by <see cref="HipPrelude"/> first; the block size header of the source
/// (<see cref="SlangCompiler.CudaThreadsHeader"/>) is kept as the first line, followed by the code object (an ELF image). Kernels of
/// more than 256 threads get <c>__launch_bounds__</c> of their block size. Each kernel gets only the prelude declarations it reaches
/// (<see cref="HipPreludeIndex"/>); one hiprtc rejects with them is compiled again with the whole prelude (counted in
/// <see cref="Statistics"/>), so the selection costs time when it misses, never a kernel. The kernels assume 32-lane subgroups, as on
/// CUDA: RDNA targets compile for wave32, CDNA targets (wave64 only) run them as two logical 32-lane warps per wavefront (hip_compat.h). Needs no
/// GPU. Thread-safe: hiprtc compiles one program at a time per process, so concurrent kernels compile in worker processes
/// (<see cref="HiprtcWorkerPool"/>, #2399; <see cref="HipProviderOptions.CompileProcesses"/>) and in this process when none can run.
/// </summary>
internal sealed partial class HiprtcTranslator : KernelTranslator
{
    /// <summary>Version of the options and the source rewriting; part of every cache key.</summary>
    private const string OptionsVersion = "3";

    /// <summary>Headers Slang's prelude includes, all served by hiprtc's built-in runtime header or the HIP prelude.</summary>
    private static readonly (string Name, string Text)[] s_headers =
    [
        ("cuda_fp16.h", "// hiprtc has the half types built in\n"),
        ("cuda_bf16.h", "// hiprtc has the bfloat16 types built in\n"),
        ("cuda_fp8.h", "// hiprtc has the 8-bit float types built in\n"),
        ("optix.h", "// no OptiX on HIP\n"),
        ("cstdint", "// the HIP prelude defines the fixed-width integer types\n"),
        ("stdio.h", "// no stdio in device code\n"),
    ];

    /// <summary>
    /// hiprtc compiles one program at a time per process (#2078: 8 threads take as long as one, 8 processes 6.7x less); in-process
    /// calls wait here instead of inside hiprtc, so <see cref="Statistics"/> times the compiles themselves.
    /// </summary>
    private static readonly Lock s_compileLock = new();

    private static long s_ticks;
    private static int s_compiled;
    private static int s_rescued;

    /// <param name="architecture">The AMD GPU architecture (<c>gfx1100</c>), as <see cref="HipCodeGenerator.TryParseCodeTarget"/> returns it.</param>
    public HiprtcTranslator(string architecture)
    {
        Architecture = architecture;
    }

    /// <summary>The architecture the code objects are compiled for.</summary>
    public string Architecture { get; }

    /// <inheritdoc />
    public override ShaderTarget Target => ShaderTarget.HipCode;

    /// <inheritdoc />
    public override ShaderTarget SourceTarget => ShaderTarget.CudaSource;

    /// <inheritdoc />
    public override string Id => $"hiprtc{HiprtcVersion}|{Architecture}|{OptionsVersion}|{HipPrelude.Digest}";

    /// <summary>
    /// Kernels this process compiled with hiprtc, the time hiprtc spent compiling them (one at a time) and the kernels that compiled
    /// only with the whole prelude, not with their selection (diagnostics; a nonzero count means the index misses a dependency, see
    /// tools/hip/make-hip-prelude.py).
    /// </summary>
    public static (int Kernels, TimeSpan Time, int WholePrelude) Statistics =>
        (Volatile.Read(ref s_compiled), Stopwatch.GetElapsedTime(0, Volatile.Read(ref s_ticks)), Volatile.Read(ref s_rescued));

    /// <summary>The hiprtc version, or null when hiprtc is not installed.</summary>
    public static unsafe Version? HiprtcVersion
    {
        get
        {
            HipLibraries.EnsureResolver();
            try
            {
                int major;
                int minor;
                return HiprtcApi.hiprtcVersion(&major, &minor) == 0 ? new Version(major, minor) : null;
            }
            catch (DllNotFoundException)
            {
                return null;
            }
        }
    }

    /// <summary>The hiprtc options of a kernel for <paramref name="architecture"/>: wave32 on RDNA, the only wavefront size (64) on CDNA.</summary>
    internal static string[] Options(string architecture) =>
        [$"--offload-arch={architecture}", "-O3", "-std=c++17", "-w", HipDeviceProperties.IsCdna(architecture) ? "-mwavefrontsize64" : "-mno-wavefrontsize64",
            "-DSLANG_CUDA_ENABLE_HALF", "-DSLANG_CUDA_ENABLE_BF16", "-DSLANG_CUDA_ENABLE_FP8"];

    /// <inheritdoc />
    /// <exception cref="KernelCompilationException">hiprtc rejected the source, or hiprtc is not installed.</exception>
    public override byte[] Translate(string name, string entryPoint, byte[] code)
    {
        string source = Encoding.UTF8.GetString(code);
        int headerEnd = source.IndexOf('\n');
        string threadsLine = source.StartsWith(SlangCompiler.CudaThreadsHeader, StringComparison.Ordinal) && headerEnd > 0 ? source[..(headerEnd + 1)] : "";
        if (source.Contains(SlangCompiler.CudaSharedHeader, StringComparison.Ordinal) || source.Contains(SlangCompiler.CudaTensorMapsHeader, StringComparison.Ordinal))
        {
            throw new KernelCompilationException($"Kernel {name}:{entryPoint} is a CUDA C++ kernel with dynamic shared memory or tensor maps, which the HIP provider does not take.");
        }

        string fileName = $"{Path.GetFileNameWithoutExtension(name)}_{entryPoint}.hip";
        string original = source;
        source = WithLaunchBounds(HipPrelude.Apply(original, select: !DiagnosticSwitches.FullPrelude), threadsLine);
        byte[] binary;
        try
        {
            try
            {
                binary = Compile(source, fileName, Options(Architecture));
            }
            catch (KernelCompilationException) when (!DiagnosticSwitches.FullPrelude)
            {
                // The selection missed something the kernel needs (or the kernel is wrong: then the whole prelude fails too, with its log).
                source = WithLaunchBounds(HipPrelude.Apply(original), threadsLine);
                binary = Compile(source, fileName, Options(Architecture));
                Interlocked.Increment(ref s_rescued);
            }
        }
        catch (DllNotFoundException e)
        {
            throw new KernelCompilationException($"Kernel {name}:{entryPoint} needs hiprtc, which is not installed (ROCm / the HIP SDK, or SHARPLIGHT_HIP_RUNTIME_DIR): {e.Message}");
        }

        Interlocked.Increment(ref s_compiled);
        if (DiagnosticSwitches.DumpSourceDirectory is { } dump)
        {
            Directory.CreateDirectory(dump);
            string stem = Path.Combine(dump, $"{Path.GetFileNameWithoutExtension(name)}_{entryPoint}_{Environment.CurrentManagedThreadId}_{Stopwatch.GetTimestamp()}");
            File.WriteAllText(stem + ".hip", source);
            File.WriteAllBytes(stem + ".hsaco", binary);
        }

        return [.. Encoding.UTF8.GetBytes(threadsLine), .. binary];
    }

    /// <summary>Adds <c>__launch_bounds__(threads)</c> to the kernels of blocks above 256 threads (hiprtc's register budget assumes 1,024 otherwise).</summary>
    private static string WithLaunchBounds(string source, string threadsLine)
    {
        if (threadsLine.Length == 0)
        {
            return source;
        }

        int threads = 1;
        foreach (var size in threadsLine[SlangCompiler.CudaThreadsHeader.Length..].Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            threads *= int.Parse(size, CultureInfo.InvariantCulture);
        }

        return threads <= 256 ? source : KernelEntryPattern().Replace(source, m => m.Value.Contains("__launch_bounds__", StringComparison.Ordinal)
            ? m.Value
            : m.Value.Replace("__global__", $"__global__ __launch_bounds__({threads})", StringComparison.Ordinal));
    }

    [GeneratedRegex(@"extern\s+""C""\s+__global__[^{;]*\)\s*\{")]
    private static partial Regex KernelEntryPattern();

    /// <summary>
    /// Compiles one source with hiprtc and returns its code object: in a worker process (<see cref="HiprtcWorkerPool"/>, #2399), else
    /// in this process.
    /// </summary>
    /// <exception cref="KernelCompilationException">hiprtc rejected the source.</exception>
    internal static byte[] Compile(string source, string fileName, string[] options)
    {
        HipLibraries.EnsureResolver();
        long start = Stopwatch.GetTimestamp();
        if (HiprtcWorkerPool.Shared.TryCompile(source, fileName, options, s_headers, out byte[] code, out string log, out int result))
        {
            // One compile per worker at a time: the round trip is the compile (plus a few ms of pipe I/O), not a wait.
            Interlocked.Add(ref s_ticks, Stopwatch.GetTimestamp() - start);
            return result == 0 ? code : throw new KernelCompilationException($"hiprtc rejected {fileName} ({result}):\n{Errors(log)}");
        }

        return CompileInProcess(source, fileName, options);
    }

    /// <summary>Compiles one source with this process's hiprtc (one compile at a time, <see cref="s_compileLock"/>).</summary>
    /// <exception cref="KernelCompilationException">hiprtc rejected the source.</exception>
    internal static unsafe byte[] CompileInProcess(string source, string fileName, string[] options)
    {
        HipLibraries.EnsureResolver();
        var pinned = new List<nint>();
        try
        {
            byte* Utf8(string s)
            {
                nint p = Marshal.StringToCoTaskMemUTF8(s);
                pinned.Add(p);
                return (byte*)p;
            }

            byte** headerTexts = stackalloc byte*[s_headers.Length];
            byte** headerNames = stackalloc byte*[s_headers.Length];
            for (int i = 0; i < s_headers.Length; i++)
            {
                headerNames[i] = Utf8(s_headers[i].Name);
                headerTexts[i] = Utf8(s_headers[i].Text);
            }

            nint program;
            HiprtcApi.Check(HiprtcApi.hiprtcCreateProgram(&program, Utf8(source), Utf8(fileName), s_headers.Length, headerTexts, headerNames), "hiprtcCreateProgram");
            try
            {
                byte** opts = stackalloc byte*[options.Length];
                for (int i = 0; i < options.Length; i++)
                {
                    opts[i] = Utf8(options[i]);
                }

                int result;
                lock (s_compileLock)
                {
                    long start = Stopwatch.GetTimestamp();
                    result = HiprtcApi.hiprtcCompileProgram(program, options.Length, opts);
                    Interlocked.Add(ref s_ticks, Stopwatch.GetTimestamp() - start);
                }

                if (result != 0)
                {
                    throw new KernelCompilationException($"hiprtc rejected {fileName} ({result}):\n{Log(program)}");
                }

                nuint size;
                HiprtcApi.Check(HiprtcApi.hiprtcGetCodeSize(program, &size), "hiprtcGetCodeSize");
                var binary = new byte[(int)size];
                fixed (byte* p = binary)
                {
                    HiprtcApi.Check(HiprtcApi.hiprtcGetCode(program, p), "hiprtcGetCode");
                }

                return binary;
            }
            finally
            {
                HiprtcApi.hiprtcDestroyProgram(&program);
            }
        }
        finally
        {
            foreach (nint p in pinned)
            {
                Marshal.FreeCoTaskMem(p);
            }
        }
    }

    private static unsafe string Log(nint program)
    {
        nuint size;
        if (HiprtcApi.hiprtcGetProgramLogSize(program, &size) != 0 || size == 0)
        {
            return "";
        }

        var log = new byte[(int)size];
        fixed (byte* p = log)
        {
            HiprtcApi.hiprtcGetProgramLog(program, p);
        }

        return Errors(Encoding.UTF8.GetString(log));
    }

    /// <summary>The error lines of a hiprtc log (at most 20), or its first 40 lines when none says error.</summary>
    private static string Errors(string log)
    {
        // Only the errors: the full log repeats the whole prelude context of every note.
        var lines = log.TrimEnd('\0').Split('\n');
        var errors = lines.Where(l => l.Contains("error", StringComparison.Ordinal)).Take(20).ToArray();
        return string.Join('\n', errors.Length > 0 ? errors : lines.Take(40));
    }
}
