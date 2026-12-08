using System.Text.RegularExpressions;
using Xunit;

namespace Sharplight.Core.Tests.Storage;

/// <summary>
/// Every component gets its data paths from the storage layout: no source file of the libraries, Studio or the samples asks the
/// operating system for well-known folders, the temporary folder or the application folder, except the few listed here that only
/// read from them (native libraries next to the app, the web content root) and the layout's own environment.
/// </summary>
public sealed partial class StorageWritersTests
{
    /// <summary>Files allowed to use the patterns, with the reason.</summary>
    private static readonly Dictionary<string, string> s_allowed = new(StringComparer.Ordinal)
    {
        ["src/Sharplight.Import.Diffusers/Qwen3VlVocabulary.cs"] = "Not a data path: a directory name that cannot exist, so the Hugging Face readers find no companion files for the embedded Qwen3-VL vocabulary and MiniMax H3's synthesized text-encoder configuration.",
        ["src/Sharplight.Import.Diffusers/T5Vocabulary.cs"] = "Not a data path: a directory name that cannot exist, so the tokenizer translator finds no companion files for the embedded T5 vocabulary.",
        ["src/Sharplight.Core/Storage/StorageEnvironment.cs"] = "the one place that reads the process environment for the layout",
        ["src/Sharplight.Core/Storage/SystemStorageFolders.cs"] = "the platform conventions of the system folders",
        ["src/Sharplight.Import.HuggingFace/OmniVoiceHfMapping.cs"] = "looks up the base model's audio tokenizer in the Hugging Face cache, huggingface_hub's own folder (read only, #194)",
        ["src/Sharplight.Audio/Native/NativeAudioLibrary.cs"] = "loads the native library shipped next to the app (read only)",
        ["src/Sharplight.Video/Ffmpeg/FfmpegLoader.cs"] = "loads the bundled FFmpeg libraries shipped next to the app (read only)",
        ["src/Sharplight.Vulkan/VulkanLibrary.cs"] = "loads the Vulkan loader shipped next to the app (read only)",
        ["src/Sharplight.WebGpu/Interop/WebGpuLibrary.cs"] = "loads a WebGPU library (wgpu-native / Dawn) shipped next to the app (read only, #2093)",
        ["src/Sharplight.Cuda/Interop/CudaLibraries.cs"] = "loads the redistributable CUDA libraries shipped next to the app (read only)",
        ["src/Sharplight.Hip/HiprtcWorkerPool.cs"] = "looks up the hiprtc worker program (#2399) shipped next to the app, also under runtimes/<rid>/native (read only)",
        ["src/Sharplight.Cpu/NativeCpuLibrary.cs"] = "loads the native CPU kernel library (SME #1803, AMX #2036) shipped next to the app (read only)",
        ["apps/Sharplight.Studio/Services/Documents/PdfCheckCommand.cs"] = "--pdf-check (#720): looks up PDFium next to the executable (read only) and renders a generated PDF in a temp folder it deletes again",
        ["apps/Sharplight.Studio/Services/CodingTools/OpenCodeTool.cs"] = "Settings > Coding tools (#1003, #1066): OpenCode's own config file (~/.config/opencode/opencode.json under XDG_CONFIG_HOME), not Sharplight data",
        ["apps/Sharplight.Studio/Services/CodingTools/CodingToolsService.cs"] = "Settings > Coding tools (#1003): the user's home, where ~/.claude/settings.json and ~/.codex/config.toml live (third-party config, not Sharplight data)",
        ["apps/Sharplight.Studio/Services/Server/KestrelApiServer.cs"] = "ASP.NET content root (read only, no static files)",
        ["samples/Sharplight.Cli/HttpServer.cs"] = "ASP.NET content root (read only, no static files)",
    };

    [Fact]
    public void NoComponent_PicksItsOwnDataFolder()
    {
        var root = FindRepositoryRoot();
        var offenders = new List<string>();
        foreach (var folder in new[] { "src", "apps", "samples" })
        {
            foreach (var file in Directory.EnumerateFiles(Path.Combine(root, folder), "*.cs", SearchOption.AllDirectories))
            {
                var relative = Path.GetRelativePath(root, file).Replace('\\', '/');
                if (relative.Contains("/obj/", StringComparison.Ordinal) || relative.Contains("/bin/", StringComparison.Ordinal) || s_allowed.ContainsKey(relative))
                {
                    continue;
                }

                var lines = File.ReadAllLines(file);
                for (int i = 0; i < lines.Length; i++)
                {
                    var code = lines[i].TrimStart();
                    if (!code.StartsWith("//", StringComparison.Ordinal) && Forbidden().IsMatch(code))
                    {
                        offenders.Add($"{relative}:{i + 1}: {code}");
                    }
                }
            }
        }

        Assert.True(offenders.Count == 0, "Use StorageLayout (Sharplight.Storage) for data paths instead of:\n" + string.Join("\n", offenders));
        Assert.All(s_allowed.Keys, path => Assert.True(File.Exists(Path.Combine(root, path)), $"{path} is allowed but no longer exists."));
    }

    private static string FindRepositoryRoot()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, "Sharplight.slnx")))
        {
            directory = directory.Parent;
        }

        return directory?.FullName ?? throw new InvalidOperationException("The repository root (Sharplight.slnx) was not found.");
    }

    [GeneratedRegex(@"GetFolderPath\(|SpecialFolder\.|GetTempPath\(|GetTempFileName\(|AppContext\.BaseDirectory|""XDG_[A-Z_]+""|""(LOCAL)?APPDATA""")]
    private static partial Regex Forbidden();
}
