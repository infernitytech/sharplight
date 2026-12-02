using System.Diagnostics;

namespace Sharplight.Metal;

/// <summary>
/// Apple's offline Metal compiler (<c>metal</c> and <c>metallib</c>, found through <c>xcrun -sdk macosx -f</c>), which turns a kernel's MSL into
/// a metallib (AIR) at precompilation time. Only Xcode (or its separately downloaded Metal toolchain) installs it: end users' Macs
/// usually lack it, so it is used by the portable stage (<see cref="MetalProvider.CompilePortableAsync"/>) on the machine that
/// precompiles a package, never while a model loads. Thread-safe; each compile runs two processes in a temporary directory.
/// </summary>
internal sealed class MetalToolchain
{
    /// <summary>
    /// The deployment target of the AIR (<c>-mmacosx-version-min</c>): the provider's minimum OS (buffer GPU addresses need macOS 13),
    /// so a metallib built with a newer SDK still loads on every Mac the provider runs on. Its language version is Metal 3.0; a kernel
    /// that needs more fails to compile and keeps loading from MSL.
    /// </summary>
    internal const string DeploymentTarget = "13.0";

    private static readonly Lazy<MetalToolchain?> s_default = new(Find);
    private static string s_missingReason = "";

    private readonly string _metal;
    private readonly string _metallib;

    private MetalToolchain(string metal, string metallib)
    {
        _metal = metal;
        _metallib = metallib;
    }

    /// <summary>The toolchain of this machine, or null (not macOS, no Xcode / Metal toolchain, or <c>SHARPLIGHT_MTL_METALLIB=0</c>).</summary>
    public static MetalToolchain? Default => s_default.Value;

    /// <summary>Why <see cref="Default"/> is null (empty when it is not).</summary>
    public static string MissingReason
    {
        get
        {
            _ = s_default.Value;
            return s_missingReason;
        }
    }

    /// <summary>The <c>metal</c> compiler's path (reports).</summary>
    public string Compiler => _metal;

    private static MetalToolchain? Find()
    {
        if (!DiagnosticSwitches.Metallibs)
        {
            s_missingReason = "SHARPLIGHT_MTL_METALLIB=0";
            return null;
        }

        if (!OperatingSystem.IsMacOS())
        {
            s_missingReason = "the Metal toolchain only exists on macOS";
            return null;
        }

        string? metal = Locate("metal", out string? error);
        string? metallib = metal is null ? null : Locate("metallib", out error);
        if (metal is null || metallib is null)
        {
            s_missingReason = $"no Metal toolchain (xcrun: {error}); install Xcode or run 'xcodebuild -downloadComponent MetalToolchain'";
            return null;
        }

        return new MetalToolchain(metal, metallib);
    }

    private static string? Locate(string tool, out string? error)
    {
        var (exit, output, errors) = Run("xcrun", ["-sdk", "macosx", "-f", tool], null, CancellationToken.None);
        string path = output.Trim();
        error = exit == 0 ? null : (errors.Trim().Length > 0 ? errors.Trim() : $"exit code {exit}");
        return exit == 0 && File.Exists(path) ? path : null;
    }

    /// <summary>
    /// Compiles one kernel's MSL into a metallib with the options pipeline creation uses at load (fast math off, see
    /// <see cref="DiagnosticSwitches.FastMath"/>); null with <paramref name="error"/> when the compiler rejects it.
    /// </summary>
    /// <exception cref="OperationCanceledException"><paramref name="cancellationToken"/> was cancelled (the compiler process is killed).</exception>
    public byte[]? Compile(string source, out string? error, CancellationToken cancellationToken)
    {
        string directory = Directory.CreateTempSubdirectory("sharplight-metallib-").FullName;
        try
        {
            string metal = Path.Combine(directory, "kernel.metal");
            string air = Path.Combine(directory, "kernel.air");
            string library = Path.Combine(directory, "kernel.metallib");
            File.WriteAllText(metal, source);
            // Kernels on Metal 4 tensor operations need language version 4.0 (and macOS 26) like at run time (MetalTensorOps.Configure).
            string[] arguments = MetalTensorOps.Uses(source)
                ? ["-c", "-fno-fast-math", "-std=metal4.0", "-mmacosx-version-min=26.0", "-w", "-o", air, metal]
                : ["-c", "-fno-fast-math", $"-mmacosx-version-min={DeploymentTarget}", "-w", "-o", air, metal];
            var (exit, _, errors) = Run(_metal, arguments, directory, cancellationToken);
            if (exit == 0)
            {
                (exit, _, errors) = Run(_metallib, ["-o", library, air], directory, cancellationToken);
            }

            error = exit == 0 ? null : FirstLines(errors, exit);
            return exit == 0 && File.Exists(library) ? File.ReadAllBytes(library) : null;
        }
        finally
        {
            try
            {
                Directory.Delete(directory, recursive: true);
            }
            catch (IOException)
            {
                // A leftover temporary directory only costs disk space.
            }
        }
    }

    private static string FirstLines(string text, int exit)
    {
        var lines = text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Take(3).ToList();
        return lines.Count == 0 ? $"exit code {exit}" : string.Join(" | ", lines);
    }

    private static (int Exit, string Output, string Errors) Run(string file, IReadOnlyList<string> arguments, string? directory, CancellationToken cancellationToken)
    {
        var start = new ProcessStartInfo(file)
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        if (directory is not null)
        {
            start.WorkingDirectory = directory;
        }

        foreach (string argument in arguments)
        {
            start.ArgumentList.Add(argument);
        }

        Process process;
        try
        {
            process = Process.Start(start) ?? throw new InvalidOperationException($"{file} did not start.");
        }
        catch (System.ComponentModel.Win32Exception e)
        {
            return (-1, "", e.Message);
        }

        using (process)
        {
            var output = process.StandardOutput.ReadToEndAsync(CancellationToken.None);
            var errors = process.StandardError.ReadToEndAsync(CancellationToken.None);
            try
            {
                process.WaitForExitAsync(cancellationToken).GetAwaiter().GetResult();
            }
            catch (OperationCanceledException)
            {
                try
                {
                    process.Kill(entireProcessTree: true);
                }
                catch (InvalidOperationException)
                {
                    // It has exited meanwhile.
                }

                throw;
            }

            return (process.ExitCode, output.GetAwaiter().GetResult(), errors.GetAwaiter().GetResult());
        }
    }
}
