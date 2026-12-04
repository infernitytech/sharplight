using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// The separate speech models of a chat model's own voice (#1058, #1187: MiniCPM-o 4.5's TTS GGUF and token2wav set beside the text GGUF, or
/// MiniCPM-o 2.6's TTS folder alone, #1162,
/// <see cref="ModelImporterCatalog.FindPairedModels"/>), with the device memory they take once loaded: their weights read from the files'
/// starts (<see cref="IModelImporter.OpenHeader"/>) plus a quarter of that and a fixed margin per model for their activations and state.
/// </summary>
internal sealed class ChatSpeechModels
{
    /// <summary>Activation and state bytes per weight byte of a speech model.</summary>
    private const double ActivationFactor = 0.25;

    /// <summary>Fixed activation and state bytes per speech model.</summary>
    private const long ActivationMargin = 256L << 20;

    private ChatSpeechModels(string generator, string? decoder, ModelFootprint footprint)
    {
        Generator = generator;
        Decoder = decoder;
        Footprint = footprint;
    }

    /// <summary>The speech generator (<see cref="Vision.AuxiliaryRoles.SpeechGenerator"/>: the TTS model).</summary>
    public string Generator { get; }

    /// <summary>The speech decoder (<see cref="Vision.AuxiliaryRoles.SpeechDecoder"/>: token2wav), or null when the generator makes audio itself (MiniCPM-o 2.6's TTS, #1162).</summary>
    public string? Decoder { get; }

    /// <summary>The device memory of both models once loaded.</summary>
    public ModelFootprint Footprint { get; }

    /// <summary>
    /// The own-voice models of the chat model at <paramref name="path"/>, or null: when <see cref="ChatModelOptions.OwnVoice"/> is off or the
    /// service options bring their own speech output (the paired models are then not looked for), or when there are none.
    /// </summary>
    /// <param name="importers">The importers that find and size the models.</param>
    /// <param name="path">The chat model file or directory.</param>
    /// <param name="chat">The chat model's options.</param>
    public static ChatSpeechModels? Find(ModelImporterCatalog importers, string path, ChatModelOptions chat)
    {
        ArgumentNullException.ThrowIfNull(importers);
        ArgumentNullException.ThrowIfNull(chat);
        if (!chat.OwnVoice || chat.Service.SpeechOutput is not null)
        {
            return null;
        }

        var paired = importers.FindPairedModels(path);
        if (!paired.TryGetValue(Vision.AuxiliaryRoles.SpeechGenerator, out var generator))
        {
            return null;
        }

        string? decoder = paired.TryGetValue(Vision.AuxiliaryRoles.SpeechDecoder, out var d) ? d : null;
        long weights = WeightBytes(importers, generator) + (decoder is null ? 0 : WeightBytes(importers, decoder));
        int models = decoder is null ? 1 : 2;
        return new ChatSpeechModels(generator, decoder, new ModelFootprint(weights, 0, (long)(weights * ActivationFactor) + (models * ActivationMargin)));
    }

    /// <summary>
    /// The device the models load on, at their first use: the chat model's first device, or <paramref name="fallback"/> (the CPU of an offloading
    /// load) when that device has less than <see cref="Footprint"/> free by then (other models took the room the host admitted the chat model with);
    /// null without devices.
    /// </summary>
    /// <param name="devices">The chat model's pipeline devices.</param>
    /// <param name="fallback">The chat model's fallback device, or null.</param>
    /// <param name="log">Receives the choice when it is the fallback.</param>
    public DeviceSlot? PickDevice(IList<DeviceSlot> devices, DeviceSlot? fallback, Action<string>? log)
    {
        if (devices.Count == 0)
        {
            return fallback;
        }

        var primary = devices[0];
        long free = primary.Device.AvailableMemory;
        if (fallback is null || free >= Footprint.Total)
        {
            return primary;
        }

        log?.Invoke($"Speech output: {free / 1048576.0:F0} MiB free on {primary.Device.Info.Name}, {Footprint.Total / 1048576.0:F0} MiB needed; loading it on {fallback.Device.Info.Name}.");
        return fallback;
    }

    private static long WeightBytes(ModelImporterCatalog importers, string path)
    {
        if (!importers.TryFind(path, out var importer))
        {
            return FileBytes(path);
        }

        var source = importer.OpenHeader(path);
        try
        {
            // Formats may store a model without a source weight table (packages): their files are complete.
            return source.Weights.Count > 0 ? source.Weights.Values.Sum(w => w.ByteSize) : FileBytes(path);
        }
        finally
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }

    private static long FileBytes(string path)
    {
        if (File.Exists(path))
        {
            return new FileInfo(path).Length;
        }

        return Directory.Exists(path) ? new DirectoryInfo(path).EnumerateFiles("*", SearchOption.AllDirectories).Sum(f => f.Length) : 0;
    }
}
