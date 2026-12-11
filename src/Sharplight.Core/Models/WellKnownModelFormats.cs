using Sharplight.Package;

namespace Sharplight.Models;

/// <summary>
/// Recognises the common model formats by extension, magic or folder layout so that "no importer opens this file" can name the
/// registration that is missing (#1054). Core does not reference the importer packages: the table holds only names and strings.
/// </summary>
internal static class WellKnownModelFormats
{
    /// <summary>A recognised format.</summary>
    /// <param name="Description">What the path is, for the message ("a GGUF file").</param>
    /// <param name="Formats">The <see cref="IModelImporter.Format"/> ids of the importers that open it.</param>
    /// <param name="Registration">The call that registers the importer.</param>
    internal sealed record Entry(string Description, string[] Formats, string Registration);

    private static readonly Entry Package = new("a Sharplight package (.slm)", [ModelFormats.Slm], "services.AddPackageImporter()");
    private static readonly Entry Gguf = new("a GGUF file", [ModelFormats.Gguf], "services.AddGgufImporter()");
    private static readonly Entry Onnx = new("an ONNX model", [ModelFormats.Onnx], "services.AddOnnxImporter()");
    private static readonly Entry HuggingFace = new("a Hugging Face checkpoint", [ModelFormats.Safetensors], "services.AddHuggingFaceImporter()");
    private static readonly Entry Diffusers = new("a diffusers pipeline folder", [ModelFormats.Diffusers], "services.AddDiffusersImporter()");
    private static readonly Entry WhisperCpp = new("a whisper.cpp model", [ModelFormats.WhisperCpp], "services.AddWhisperCppImporter()");
    private static readonly Entry PyTorch = new("a PyTorch checkpoint", ["super-resolution", "triposr", "evo2", "esm3", "speechbrain-language-id"],
        "services.AddSuperResolutionImporter(), services.AddTripoSrImporter(), services.AddEvo2Importer(), services.AddEsm3Importer() or services.AddSpeechBrainLanguageIdImporter()");

    /// <summary>Recognises <paramref name="path"/>, or returns <see langword="null"/>.</summary>
    /// <param name="path">A file or directory.</param>
    public static Entry? Recognise(string path)
    {
        try
        {
            if (Directory.Exists(path))
            {
                if (File.Exists(Path.Combine(path, "model_index.json")))
                {
                    return Diffusers;
                }

                if (File.Exists(Path.Combine(path, "config.json")))
                {
                    return HuggingFace;
                }

                return Directory.EnumerateFiles(path, "*.onnx").Any() ? Onnx : null;
            }

            if (!File.Exists(path))
            {
                return null;
            }

            if (ModelPackage.IsPackage(path))
            {
                return Package;
            }

            string extension = Path.GetExtension(path).ToLowerInvariant();
            Span<byte> magic = stackalloc byte[4];
            int read;
            using (var stream = File.OpenRead(path))
            {
                read = stream.ReadAtLeast(magic, magic.Length, throwOnEndOfStream: false);
            }

            if (read == 4 && magic.SequenceEqual("GGUF"u8))
            {
                return Gguf;
            }

            // whisper.cpp files start with the little-endian 'ggml' magic (bytes "lmgg").
            if (read == 4 && magic.SequenceEqual("lmgg"u8))
            {
                return WhisperCpp;
            }

            return extension switch
            {
                ".slm" => Package,
                ".gguf" => Gguf,
                ".onnx" => Onnx,
                ".safetensors" => HuggingFace,
                ".pth" or ".pt" or ".ckpt" => PyTorch,
                _ => null,
            };
        }
        catch (IOException)
        {
            return null;
        }
        catch (UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>
    /// The hint appended to the "no importer" message: the missing registration when the format's importer is not registered, or
    /// <see langword="null"/> when the path is not recognised or its importer is registered (it then rejected the content).
    /// </summary>
    /// <param name="path">The path no importer opened.</param>
    /// <param name="registeredFormats">The formats of the registered importers.</param>
    public static string? MissingRegistration(string path, IEnumerable<string> registeredFormats)
    {
        if (Recognise(path) is not { } entry)
        {
            return null;
        }

        var registered = new HashSet<string>(registeredFormats, StringComparer.OrdinalIgnoreCase);
        if (entry.Formats.Any(registered.Contains))
        {
            return null;
        }

        return $"'{Path.GetFileName(Path.TrimEndingDirectorySeparator(path))}' looks like {entry.Description}; register its importer with "
            + $"{entry.Registration} (or services.AddSharplightImporters() / services.AddSharplight() of the Sharplight package for every format).";
    }
}
