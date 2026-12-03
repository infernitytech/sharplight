using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using Sharplight.Shaders;
using SlangShaderSharp;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// SPIR-V without spirv-opt on every OS (#1112): Slang's <c>slang-glslang</c> (SPIRV-Tools) is left out of the build, and a SPIR-V
/// compile does not load it even where it lies under the name Slang opens (<c>libslang-glslang-&lt;version&gt;.so</c> / <c>.dylib</c>,
/// <c>slang-glslang.dll</c> on Windows). Before, only Windows found it, so its kernels differed from Linux's and macOS's.
/// </summary>
public sealed partial class SlangGlslangTests
{
    private const string Source = """
        struct Params { float* x; float* y; uint n; };
        [[vk::push_constant]] Params p;
        [shader("compute")] [numthreads(64, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID)
        {
            float s = 0;
            for (uint i = 0; i < 4; i++) { s += p.x[id.x * 4 + i]; }
            p.y[id.x] = s;
        }
        """;

    [Fact]
    public void BuildOutputHasNoSlangGlslang()
    {
        var files = Directory.EnumerateFiles(AppContext.BaseDirectory, "*", SearchOption.AllDirectories).Select(Path.GetFileName).ToList();
        Assert.Contains(files, name => name!.Contains("slang-compiler", StringComparison.Ordinal));
        Assert.DoesNotContain(files, name => name!.Contains("slang-glslang", StringComparison.Ordinal));
    }

    [Fact]
    public void SpirvCompileDoesNotLoadSlangGlslang()
    {
        Assert.SkipUnless(KernelCompiler.IsAvailable, "Slang: " + KernelCompiler.UnavailableReason);
        string version = typeof(Slang).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()!.InformationalVersion.Split('+')[0];
        string? shipped = PackageGlslang(version);
        Assert.SkipWhen(shipped is null, $"No SlangShaderSharp {version} slang-glslang for {RuntimeInformation.RuntimeIdentifier} in the NuGet packages folder");

        Compile(); // loads the compiler, so its folder is known
        string compiler = LoadedModules().First(path => Path.GetFileName(path).Contains("slang-compiler", StringComparison.Ordinal));
        string numeric = string.Join('.', version.Split('.').Take(2));
        string name = OperatingSystem.IsWindows() ? "slang-glslang.dll"
            : OperatingSystem.IsMacOS() ? $"libslang-glslang-{numeric}.dylib" : $"libslang-glslang-{numeric}.so";
        string copy = Path.Combine(Path.GetDirectoryName(compiler)!, name);
        File.Copy(shipped!, copy, overwrite: true);
        try
        {
            // A new global session: Slang remembers a failed downstream compiler load per global session.
            byte[] code = Compile();
            Assert.True(code.Length > 0);
            Assert.DoesNotContain(LoadedModules(), path => Path.GetFileName(path).Contains("slang-glslang", StringComparison.Ordinal));
        }
        finally
        {
            // Windows keeps a loaded DLL locked; the assertion above has already failed then.
            try
            {
                File.Delete(copy);
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException)
            {
            }
        }
    }

    private static byte[] Compile()
    {
        using var global = SlangGlobalSession.Create();
        using var session = new SlangKernelSession(global, SlangCompileTarget.Spirv, SlangCompiler.TargetProfile(ShaderTarget.SpirV),
            AppContext.BaseDirectory, []);
        session.Link("glslang_probe", "glslang_probe.slang", Source, "main");
        return session.GenerateCode();
    }

    /// <summary>Paths of the native libraries in this process (dyld's images on macOS, /proc/self/maps on Linux).</summary>
    private static List<string> LoadedModules()
    {
        if (OperatingSystem.IsMacOS())
        {
            var images = new List<string>();
            uint count = DyldImageCount();
            for (uint i = 0; i < count; i++)
            {
                if (Marshal.PtrToStringUTF8(DyldImageName(i)) is { Length: > 0 } image)
                {
                    images.Add(image);
                }
            }

            return images;
        }

        if (OperatingSystem.IsLinux())
        {
            return File.ReadLines("/proc/self/maps").Select(line => line.IndexOf('/') is var at and >= 0 ? line[at..] : "")
                .Where(path => path.Length > 0).Distinct().ToList();
        }

        using var process = Process.GetCurrentProcess();
        return process.Modules.Cast<ProcessModule>().Select(module => module.FileName).Where(path => !string.IsNullOrEmpty(path)).ToList();
    }

    [LibraryImport("/usr/lib/libSystem.dylib", EntryPoint = "_dyld_image_count")]
    private static partial uint DyldImageCount();

    [LibraryImport("/usr/lib/libSystem.dylib", EntryPoint = "_dyld_get_image_name")]
    private static partial nint DyldImageName(uint index);

    /// <summary>The package's own slang-glslang of this runtime in the NuGet packages folder, or null.</summary>
    private static string? PackageGlslang(string version)
    {
        string packages = Environment.GetEnvironmentVariable("NUGET_PACKAGES") is { Length: > 0 } configured ? configured
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".nuget", "packages");
        string file = OperatingSystem.IsWindows() ? "slang-glslang.dll" : OperatingSystem.IsMacOS() ? "libslang-glslang.dylib" : "libslang-glslang.so";
        string path = Path.Combine(packages, "slangshadersharp", version, "runtimes", RuntimeInformation.RuntimeIdentifier, "native", file);
        return File.Exists(path) ? path : null;
    }
}
