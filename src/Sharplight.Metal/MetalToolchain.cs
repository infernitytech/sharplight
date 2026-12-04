using System.Diagnostics;

namespace Sharplight.Metal;

/// <summary>
/// Apple's offline Metal compiler (<c>metal</c> and <c>metallib</c>, found through <c>xcrun -sdk macosx -f</c>; when <c>xcode-select</c> points at
/// the Command Line Tools and <c>DEVELOPER_DIR</c> is unset, retried with <c>DEVELOPER_DIR</c> set to an installed Xcode's developer directory
/// for the child processes only), which turns a kernel's MSL into
/// a metallib (AIR) at precompilation time. Only Xcode (or its separately downloaded Metal toolchain) installs it: end users' Macs
/// usually lack it, so it is used by the portable stage (<see cref="MetalProvider.CompilePortableAsync"/>) on the machine that
/// precompiles a package, never while a model loads. Thread-safe; each compile runs two processes in a temporary directory.
/// </summary>
internal sealed class MetalToolchain
{
    /// <summary>
    /// The deployment target of the AIR (<c>-mmacosx-version-min</c>): the provider's minimum OS (buffer GPU addresses need macOS 13),
    /// so a metallib built with a newer SDK still loads on every Mac the provider runs on. Its language version is Metal 3.0; kernels on
    /// tensor operations or MSL 3.2 coherent accesses get their own (<see cref="CompilerArguments"/>), any other that needs more fails to
    /// compile and keeps loading from MSL.
    /// </summary>
    internal const string DeploymentTarget = "13.0";

    private static readonly Lazy<MetalToolchain?> s_default = new(Find);
    private static string s_missingReason = "";

    private readonly string _metal;
    private readonly string _metallib;
    private readonly string? _developerDirectory;
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, bool> _unknownLanguageVersions = new(StringComparer.Ordinal);

    private MetalToolchain(string metal, string metallib, string? developerDirectory)
    {
        _metal = metal;
        _metallib = metallib;
        _developerDirectory = developerDirectory;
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

    /// <summary>
    /// The Xcode developer directory the tools were found with (<c>DEVELOPER_DIR</c> of the child processes), or null when plain
    /// <c>xcrun</c> found them (selected developer directory or the caller's own <c>DEVELOPER_DIR</c>).
    /// </summary>
    public string? DeveloperDirectory => _developerDirectory;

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

        if (Locate(null, out string? metal, out string? metallib, out string? error))
        {
            return new MetalToolchain(metal, metallib, null);
        }

        // xcode-select often points at the Command Line Tools, which have no Metal compiler, while an installed Xcode has it
        // (its MetalToolchain component): retry with DEVELOPER_DIR set for xcrun and the compiles only, unless the caller chose one.
        if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("DEVELOPER_DIR")))
        {
            foreach (string developer in XcodeDeveloperDirectories())
            {
                if (Locate(developer, out metal, out metallib, out _))
                {
                    return new MetalToolchain(metal, metallib, developer);
                }
            }
        }

        s_missingReason = $"no Metal toolchain (xcrun: {error}; no installed Xcode.app has one either); install Xcode or run "
            + "'xcodebuild -downloadComponent MetalToolchain', or select an Xcode with 'sudo xcode-select -s /Applications/Xcode.app' / DEVELOPER_DIR";
        return null;
    }

    private static bool Locate(
        string? developerDirectory,
        [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out string? metal,
        [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out string? metallib,
        out string? error)
    {
        metallib = null;
        metal = Locate("metal", developerDirectory, out error);
        if (metal is not null)
        {
            metallib = Locate("metallib", developerDirectory, out error);
        }

        return metal is not null && metallib is not null;
    }

    private static string? Locate(string tool, string? developerDirectory, out string? error)
    {
        var (exit, output, errors) = Run("xcrun", ["-sdk", "macosx", "-f", tool], null, developerDirectory, CancellationToken.None);
        string path = output.Trim();
        error = exit == 0 ? null : (errors.Trim().Length > 0 ? errors.Trim() : $"exit code {exit}");
        return exit == 0 && File.Exists(path) ? path : null;
    }

    /// <summary>
    /// Developer directories of installed Xcodes (<c>Xcode.app/Contents/Developer</c>): the usual <c>/Applications</c> names first, then
    /// what Spotlight knows by bundle identifier (<c>mdfind kMDItemCFBundleIdentifier=com.apple.dt.Xcode</c>), each once.
    /// </summary>
    internal static IEnumerable<string> XcodeDeveloperDirectories()
    {
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (string application in new[] { "/Applications/Xcode.app", "/Applications/Xcode-beta.app" })
        {
            string developer = Path.Combine(application, "Contents", "Developer");
            if (Directory.Exists(developer) && seen.Add(developer))
            {
                yield return developer;
            }
        }

        var (exit, output, _) = Run("mdfind", ["kMDItemCFBundleIdentifier=com.apple.dt.Xcode"], null, null, CancellationToken.None);
        if (exit != 0)
        {
            yield break;
        }

        foreach (string application in output.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string developer = Path.Combine(application, "Contents", "Developer");
            if (Directory.Exists(developer) && seen.Add(developer))
            {
                yield return developer;
            }
        }
    }

    /// <summary>
    /// Compiles one kernel's MSL into a metallib with the options pipeline creation uses at load (fast math off, see
    /// <see cref="DiagnosticSwitches.FastMath"/>); null with <paramref name="error"/> when the compiler rejects it.
    /// </summary>
    /// <exception cref="OperationCanceledException"><paramref name="cancellationToken"/> was cancelled (the compiler process is killed).</exception>
    public byte[]? Compile(string source, out string? error, CancellationToken cancellationToken)
    {
        string[] arguments = CompilerArguments(source);
        string? standard = Array.Find(arguments, a => a.StartsWith("-std=", StringComparison.Ordinal));
        if (standard is not null && _unknownLanguageVersions.ContainsKey(standard))
        {
            // An older Xcode (the GitHub macos-15 runner's, #1385) rejects the language version: such kernels keep loading from MSL.
            error = $"the Metal compiler ({_metal}) does not know {standard}: no metallibs for the kernels that need it";
            return null;
        }

        string directory = Directory.CreateTempSubdirectory("sharplight-metallib-").FullName;
        try
        {
            string metal = Path.Combine(directory, "kernel.metal");
            string air = Path.Combine(directory, "kernel.air");
            string library = Path.Combine(directory, "kernel.metallib");
            File.WriteAllText(metal, source);
            var (exit, _, errors) = Run(_metal, [.. arguments, "-o", air, metal], directory, _developerDirectory, cancellationToken);
            if (exit != 0 && standard is not null && RejectsLanguageVersion(errors, standard))
            {
                _unknownLanguageVersions[standard] = true;
            }

            if (exit == 0)
            {
                (exit, _, errors) = Run(_metallib, ["-o", library, air], directory, _developerDirectory, cancellationToken);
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

    /// <summary>
    /// The <c>metal</c> options for <paramref name="source"/> (before <c>-o</c>): fast math off, warnings off, and the language version and
    /// deployment target the source needs. Kernels on Metal 4 tensor operations need language version 4.0 (and macOS 26) like at run time
    /// (<see cref="MetalTensorOps.Configure"/>); kernels with MSL 3.2 cross-threadgroup accesses (<see cref="UsesCoherentDevice"/>) need 3.2
    /// (and macOS 15, where the provider offers them anyway); every other kernel builds at <see cref="DeploymentTarget"/>.
    /// </summary>
    internal static string[] CompilerArguments(string source) => MetalTensorOps.Uses(source)
        ? ["-c", "-fno-fast-math", "-std=metal4.0", "-mmacosx-version-min=26.0", "-w"]
        : UsesCoherentDevice(source)
            ? ["-c", "-fno-fast-math", "-std=metal3.2", "-mmacosx-version-min=15.0", "-w"]
            : ["-c", "-fno-fast-math", $"-mmacosx-version-min={DeploymentTarget}", "-w"];

    /// <summary>
    /// True when <paramref name="source"/> uses MSL 3.2's <c>coherent(device)</c> pointers or device-scope fences (<c>thread_scope_device</c>;
    /// common.slang's <c>XWG_LOAD</c> / <c>XWG_STORE</c> / <c>XWG_FENCE</c> with <c>SL_METAL_COHERENT</c>, #934), which the compiler rejects
    /// at the macOS 13 target's default language version (#1233).
    /// </summary>
    internal static bool UsesCoherentDevice(string source) =>
        source.Contains("coherent(device)", StringComparison.Ordinal) || source.Contains("thread_scope_device", StringComparison.Ordinal);

    /// <summary>
    /// True when the compiler's <paramref name="errors"/> say it does not know the language version <paramref name="standard"/>
    /// (<c>-std=metal4.0</c> before Xcode 26: "error: invalid value 'metal4.0' in '-std=metal4.0'"), not a kernel's own error.
    /// </summary>
    internal static bool RejectsLanguageVersion(string errors, string standard) =>
        errors.Contains($"invalid value '{standard["-std=".Length..]}' in '{standard}'", StringComparison.Ordinal);

    private static string FirstLines(string text, int exit)
    {
        var lines = text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Take(3).ToList();
        return lines.Count == 0 ? $"exit code {exit}" : string.Join(" | ", lines);
    }

    private static (int Exit, string Output, string Errors) Run(string file, IReadOnlyList<string> arguments, string? directory, string? developerDirectory, CancellationToken cancellationToken)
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

        if (developerDirectory is not null)
        {
            start.Environment["DEVELOPER_DIR"] = developerDirectory;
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
