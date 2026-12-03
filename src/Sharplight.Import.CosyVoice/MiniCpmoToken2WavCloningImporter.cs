using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Import.Gguf;
using Sharplight.Models;

namespace Sharplight.Import.CosyVoice;

/// <summary>
/// Opens MiniCPM-o 4.5's token2wav GGUF set (<see cref="MiniCpmoToken2WavImporter"/>) together with the two ONNX encoders that take a voice from a
/// recording, as Step-Audio2's <c>Token2wav.setup_cache</c> does: <c>speech_tokenizer_v2_25hz.onnx</c> (the S3 tokenizer v2, 25 Hz) and
/// <c>campplus.onnx</c> (the CAM++ x-vector) from <c>openbmb/MiniCPM-o-4_5</c>'s <c>assets/token2wav/</c>. They are looked for in the set's folder and in
/// a sibling folder <c>token2wav/</c>. Their parameters become weights under <c>speech_tokenizer.</c> and <c>campplus.</c> named by module path
/// (<see cref="CosyVoiceOnnxMapping"/>), and the front ends' filter banks become attachments, so the token2wav model gets the cloning components.
/// </summary>
/// <remarks>Registered by <c>services.AddCosyVoiceImporter()</c>. Without the ONNX files the plain GGUF set importer opens the folder (built-in voice only).</remarks>
internal sealed class MiniCpmoToken2WavCloningImporter : IModelImporter
{
    /// <summary>The S3 tokenizer v2's file name.</summary>
    public const string SpeechTokenizerFile = "speech_tokenizer_v2_25hz.onnx";

    /// <summary>The CAM++ file name.</summary>
    public const string SpeakerEncoderFile = "campplus.onnx";

    /// <summary>The sibling folder that openbmb/MiniCPM-o-4_5's <c>assets/token2wav/</c> is looked for in.</summary>
    public const string AssetsFolder = "token2wav";

    private readonly MiniCpmoToken2WavImporter _gguf = new();

    /// <inheritdoc/>
    public string Format => "minicpmo-token2wav-cloning";

    /// <inheritdoc/>
    /// <remarks>Above the GGUF set importer (10), which opens the same folder without the encoders.</remarks>
    public int Priority => 20;

    /// <inheritdoc/>
    public bool CanOpen(string path) => _gguf.CanOpen(path) && Assets(path) is not null;

    /// <summary>Opens the token2wav GGUF set with the cloning encoders.</summary>
    /// <param name="path">The <c>token2wav-gguf</c> folder or one of its files.</param>
    /// <exception cref="InvalidDataException">The set or the encoders are missing.</exception>
    public ModelSource Open(string path)
    {
        string assets = Assets(path) ?? throw new InvalidDataException($"No {SpeechTokenizerFile} and {SpeakerEncoderFile} beside {path} or in a sibling '{AssetsFolder}' folder.");
        var source = _gguf.Open(path);
        var owned = new List<IDisposable>(source.OwnedResources);
        try
        {
            var weights = new Dictionary<string, WeightInfo>(source.Weights, StringComparer.Ordinal);
            CosyVoiceImporter.MapOnnx(Path.Combine(assets, SpeechTokenizerFile), "speech_tokenizer.", CosyVoiceImporter.SpeechTokenizerName, weights, owned);
            CosyVoiceImporter.MapOnnx(Path.Combine(assets, SpeakerEncoderFile), "campplus.", static n => n, weights, owned);
            var attachments = new Dictionary<string, IWeightSource>(source.Attachments, StringComparer.Ordinal);
            AddFilters(attachments);
            return new ModelSource
            {
                Format = source.Format,
                Architecture = source.Architecture,
                Metadata = source.Metadata,
                Weights = weights,
                Attachments = attachments,
                OwnedResources = owned,
                Path = source.Path,
            };
        }
        catch
        {
            foreach (var resource in owned)
            {
                resource.Dispose();
            }

            throw;
        }
    }

    // The front ends' filter banks: the S3 tokenizer's Whisper log-mel (128 Slaney bins at 16 kHz, n_fft 400) and the flow prompt's Matcha log-mel
    // (Step-Audio2's mel_spectrogram: 80 Slaney bins from 0 to 8 kHz at 24 kHz, n_fft 1920).
    private static void AddFilters(Dictionary<string, IWeightSource> attachments)
    {
        static MemoryWeightSource Bank(int bins, int fftSize, int sampleRate, double? maxFrequency)
            => new(() => MemoryMarshal.AsBytes(SlaneyMelFilterBank.Create(bins, fftSize, sampleRate, 0.0, maxFrequency).AsSpan()).ToArray());
        attachments["speech-token-features/mel-filters"] = Bank(128, 400, 16000, null);
        attachments["prompt-features/mel-filters"] = Bank(80, 1920, 24000, 8000.0);
    }

    // The folder holding both ONNX files: the set's own folder or its sibling token2wav/; null when there is none.
    private static string? Assets(string path)
    {
        string full = Path.GetFullPath(path);
        string? folder = Directory.Exists(full) ? full : Path.GetDirectoryName(full);
        if (folder is null)
        {
            return null;
        }

        string? parent = Path.GetDirectoryName(folder.TrimEnd(Path.DirectorySeparatorChar));
        string?[] candidates = [folder, parent is null ? null : Path.Combine(parent, AssetsFolder)];
        return candidates.FirstOrDefault(c => c is not null && File.Exists(Path.Combine(c, SpeechTokenizerFile)) && File.Exists(Path.Combine(c, SpeakerEncoderFile)));
    }
}
