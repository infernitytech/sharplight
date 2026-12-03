using Sharplight.Runtime;

namespace Sharplight.Vulkan;

/// <summary>
/// Locates the Vulkan library to load. On macOS there is no system Vulkan loader, so a MoltenVK library shipped with the
/// application (the <c>Sharplight.Vulkan.MoltenVK</c> package, or <c>Contents/Frameworks</c> of an app bundle) is
/// preferred; <see cref="VulkanProviderOptions.LibraryPath"/> (else <c>SHARPLIGHT_VULKAN_LIBRARY</c>) names another library (e.g. the Vulkan SDK's <c>libvulkan.1.dylib</c>).
/// Android's system loader is <see cref="AndroidLoader"/> (no <c>.so.1</c> soname there, #32). Other platforms always use the system loader. MoltenVK is an explicit opt-in (#661): without it the provider reports
/// <see cref="MissingOnMacOS"/> as its unavailability.
/// </summary>
internal static class VulkanLibrary
{
    /// <summary>Environment variable naming the Vulkan library to load on macOS and Android (fallback of <see cref="VulkanProviderOptions.LibraryPath"/>).</summary>
    public const string EnvironmentVariable = "SHARPLIGHT_VULKAN_LIBRARY";

    /// <summary>The Vulkan loader of Android (in <c>/system/lib64</c>, part of every device since API level 24).</summary>
    public const string AndroidLoader = "libvulkan.so";

    /// <summary>File name of the bundled MoltenVK library.</summary>
    public const string MoltenVKFileName = "libMoltenVK.dylib";

    /// <summary>Why the Vulkan provider is unavailable on macOS when no Vulkan library could be loaded.</summary>
    public const string MissingOnMacOS =
        "no Vulkan library on macOS. The Vulkan provider runs there through MoltenVK, which is not a dependency of Sharplight.Vulkan: "
        + "add the Sharplight.Vulkan.MoltenVK package to the application (in the Sharplight repository: build with "
        + "-p:SharplightBundleMoltenVK=true), or set VulkanProviderOptions.LibraryPath (or " + EnvironmentVariable + ") to a Vulkan library (e.g. the Vulkan SDK's "
        + "libvulkan.1.dylib). On Apple silicon the Metal provider is the native choice.";

    private static readonly Lock s_lock = new();
    private static string? s_configured;
    private static bool s_resolved;

    /// <summary>
    /// Sets the library <see cref="Resolve"/> uses (<see cref="VulkanProviderOptions.LibraryPath"/>). Null leaves the configuration as it is.
    /// Before the Vulkan instance exists the last path wins; afterwards only the path in effect may be set again.
    /// </summary>
    /// <param name="path">The library path, or null.</param>
    /// <exception cref="InvalidOperationException">The library was already loaded and <paramref name="path"/> differs.</exception>
    public static void Configure(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return;
        }

        lock (s_lock)
        {
            if (s_resolved && !string.Equals(s_configured, path, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"VulkanProviderOptions.LibraryPath '{path}' comes too late: the Vulkan library was already loaded ({s_configured ?? "the default"}) and stays for the process.");
            }

            s_configured = path;
        }
    }

    /// <summary>
    /// The library to try before the default probing of Vortice.Vulkan (which falls back to <c>libvulkan.dylib</c>,
    /// <c>libMoltenVK.dylib</c> and the frameworks on the dynamic linker's search path), or null to use the defaults only.
    /// Android: <see cref="VulkanProviderOptions.LibraryPath"/>, <see cref="EnvironmentVariable"/> or <see cref="AndroidLoader"/>.
    /// </summary>
    public static string? Resolve()
    {
        string? configured;
        lock (s_lock)
        {
            s_resolved = true;
            configured = s_configured;
        }

        bool android = OperatingSystem.IsAndroid();
        if (!OperatingSystem.IsMacOS() && !android)
        {
            return null;
        }

        // Through the toggle registry, so that a host without an environment of its own (the C API's vulkan_library) can set it.
        configured ??= FeatureToggles.Read(EnvironmentVariable);
        if (!string.IsNullOrWhiteSpace(configured))
        {
            return configured;
        }

        if (android)
        {
            return AndroidLoader;
        }

        return Candidates().FirstOrDefault(File.Exists);
    }

    /// <summary>Where a bundled MoltenVK can be: next to the application, in its NuGet runtime folder, or in an app bundle.</summary>
    private static IEnumerable<string> Candidates()
    {
        string baseDirectory = AppContext.BaseDirectory;
        yield return Path.Combine(baseDirectory, MoltenVKFileName);
        yield return Path.Combine(baseDirectory, "runtimes", "osx-arm64", "native", MoltenVKFileName);
        yield return Path.GetFullPath(Path.Combine(baseDirectory, "..", "Frameworks", MoltenVKFileName));
        if (AppContext.GetData("NATIVE_DLL_SEARCH_DIRECTORIES") is string searchDirectories)
        {
            foreach (string directory in searchDirectories.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                yield return Path.Combine(directory, MoltenVKFileName);
            }
        }
    }
}
