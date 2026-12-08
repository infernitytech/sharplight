namespace Sharplight.Studio.Models;

/// <summary>
/// The third-party software in Studio (#1243): the NuGet packages of <c>Sharplight.Studio.csproj</c> and of the engine projects it
/// references, and the native libraries the engine ships (the vendored audio codecs of <c>third_party/</c>, Sharplight's FFmpeg build,
/// Slang, the NVIDIA redistributables). The full notices are in the <c>THIRD-PARTY-NOTICES.md</c> files of the repository; keep this
/// list in step with them and with <c>Directory.Packages.props</c> (StudioCreditsTests checks every package Studio references).
/// </summary>
internal static class ThirdPartyCredits
{
    /// <summary>The repository's third-party sources overview (versions, hashes and licenses of the vendored and built libraries).</summary>
    public const string NoticesUrl = "https://github.com/infernitytech/sharplight/blob/main/third_party/README.md";

    /// <summary>All credits, in the order the settings page shows them.</summary>
    public static IReadOnlyList<ThirdPartyCredit> All { get; } =
    [
        // Platform and user interface
        new(".NET and ASP.NET Core", "Runtime, base libraries, the in-process OpenAI / Anthropic endpoints (Kestrel)", "MIT", "https://dotnet.microsoft.com",
            "System.Numerics.Tensors", "System.IO.Packaging", "Microsoft.Extensions.DependencyInjection", "Microsoft.NET.ILLink.Tasks"),
        new("Microsoft.Extensions.AI", "Chat client abstractions", "MIT", "https://github.com/dotnet/extensions",
            "Microsoft.Extensions.AI", "Microsoft.Extensions.AI.Abstractions"),
        new("Avalonia", "User interface framework", "MIT", "https://avaloniaui.net",
            "Avalonia", "Avalonia.Desktop", "Avalonia.Themes.Fluent", "Avalonia.FreeDesktop", "Avalonia.FreeDesktop.AtSpi", "Avalonia.HarfBuzz",
            "Avalonia.Native", "Avalonia.Remote.Protocol", "Avalonia.Skia", "Avalonia.Win32", "Avalonia.X11", "Avalonia.BuildServices",
            "MicroCom.Runtime", "Tmds.DBus.Protocol"),
        new("ANGLE", "OpenGL ES on Direct3D for Avalonia on Windows", "BSD-3-Clause", "https://chromium.googlesource.com/angle/angle",
            "Avalonia.Angle.Windows.Natives"),
        new("SkiaSharp and Skia", "2D graphics", "MIT (SkiaSharp), BSD-3-Clause (Skia)", "https://github.com/mono/SkiaSharp",
            "SkiaSharp", "SkiaSharp.NativeAssets.Linux", "SkiaSharp.NativeAssets.macOS", "SkiaSharp.NativeAssets.Win32", "SkiaSharp.NativeAssets.WebAssembly"),
        new("HarfBuzzSharp and HarfBuzz", "Text shaping", "MIT", "https://github.com/harfbuzz/harfbuzz",
            "HarfBuzzSharp", "HarfBuzzSharp.NativeAssets.Linux", "HarfBuzzSharp.NativeAssets.macOS", "HarfBuzzSharp.NativeAssets.Win32",
            "HarfBuzzSharp.NativeAssets.WebAssembly"),
        new("Inter", "User interface font", "OFL-1.1 (font), MIT (Avalonia.Fonts.Inter)", "https://rsms.me/inter", "Avalonia.Fonts.Inter"),
        new("CommunityToolkit.Mvvm", "View models", "MIT", "https://github.com/CommunityToolkit/dotnet", "CommunityToolkit.Mvvm"),
        new("Markdig", "Markdown rendering", "BSD-2-Clause", "https://github.com/xoofx/markdig", "Markdig"),
        new("Velopack", "Installation and updates", "MIT", "https://velopack.io", "Velopack"),
        new("System.CommandLine", "Command line", "MIT", "https://github.com/dotnet/command-line-api", "System.CommandLine"),

        // Documents and data
        new("PdfPig", "PDF text for search", "Apache-2.0", "https://github.com/UglyToad/PdfPig", "PdfPig"),
        new("PDFium", "PDF page rendering for visual search (binaries by bblanchon/pdfium-binaries)", "BSD-3-Clause, Apache-2.0", "https://pdfium.googlesource.com/pdfium",
            "bblanchon.PDFium.Linux", "bblanchon.PDFium.macOS", "bblanchon.PDFium.Win32"),
        new("Open XML SDK", "Word, Excel and PowerPoint documents", "MIT", "https://github.com/dotnet/Open-XML-SDK",
            "DocumentFormat.OpenXml", "DocumentFormat.OpenXml.Framework"),
        new("SQLite", "Statistics and search index", "Public domain", "https://sqlite.org", "SQLite"),
        new("Microsoft.Data.Sqlite", "SQLite access", "MIT", "https://github.com/dotnet/efcore", "Microsoft.Data.Sqlite", "Microsoft.Data.Sqlite.Core"),
        new("SQLitePCLRaw", "SQLite bindings", "Apache-2.0", "https://github.com/ericsink/SQLitePCL.raw",
            "SQLitePCLRaw.bundle_e_sqlite3", "SQLitePCLRaw.config.e_sqlite3", "SQLitePCLRaw.core", "SQLitePCLRaw.provider.e_sqlite3"),
        new("StbImageSharp", "Image decoding", "Public domain", "https://github.com/StbSharp/StbImageSharp", "StbImageSharp"),

        // Engine: GPUs and kernels
        new("Slang", "Shader compiler for the Vulkan and Metal kernels", "Apache-2.0 WITH LLVM-exception", "https://github.com/shader-slang/slang"),
        new("SlangShaderSharp", "Slang bindings", "Apache-2.0 WITH LLVM-exception", "https://github.com/DominicMaas/SlangShaderSharp", "SlangShaderSharp"),
        new("Vortice.Vulkan", "Vulkan bindings", "MIT", "https://github.com/amerkoleci/Vortice.Vulkan", "Vortice.Vulkan"),
        new("NVIDIA CUDA NVRTC and cuBLASLt", "CUDA kernel compilation and matrix products (Linux and Windows x64 builds)", "NVIDIA CUDA Toolkit EULA",
            "https://docs.nvidia.com/cuda/eula/"),
        new("wgpu-native", "WebGPU for the experimental WebGPU provider (Linux, Windows x64 and macOS ARM64 builds)", "MIT or Apache-2.0",
            "https://github.com/gfx-rs/wgpu-native"),

        // Engine: audio and video
        new("miniaudio", "Audio devices; WAV, FLAC and MP3 decoding", "Unlicense or MIT-0", "https://github.com/mackron/miniaudio"),
        new("Opus, Ogg, opusfile, Vorbis", "Opus and Vorbis audio (Xiph.Org)", "BSD-3-Clause", "https://xiph.org"),
        new("FFmpeg", "Video and audio containers, codecs, scaling, resampling (Sharplight's own LGPL build, linked dynamically)", "LGPL-2.1-or-later",
            "https://ffmpeg.org"),
        new("FFmpeg.AutoGen", "FFmpeg bindings", "MIT", "https://github.com/Ruslan-B/FFmpeg.AutoGen", "FFmpeg.AutoGen"),
        new("libvpx, dav1d, SVT-AV1, OpenH264, zlib", "VP8 / VP9, AV1 and H.264 codecs and compression inside the FFmpeg libraries",
            "BSD-3-Clause, BSD-2-Clause, BSD-3-Clause-Clear, Zlib", "https://github.com/infernitytech/sharplight/blob/main/src/Sharplight.Video/THIRD-PARTY-NOTICES.md"),
    ];
}
