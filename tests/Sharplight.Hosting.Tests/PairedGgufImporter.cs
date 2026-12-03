using Sharplight.Import.Gguf;
using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// Opens one GGUF chat model like <see cref="GgufImporter"/> and reports two other GGUF files as its own-voice models
/// (<see cref="IModelImporter.FindPairedModels"/>), counting how often it is asked.
/// </summary>
internal sealed class PairedGgufImporter(string chat, string generator, string decoder) : IModelImporter
{
    private readonly GgufImporter _gguf = new();

    /// <summary>Calls of <see cref="FindPairedModels"/>.</summary>
    public int PairedLookups { get; private set; }

    public string Format => "paired-gguf";

    public int Priority => 100;

    public bool CanOpen(string path) => string.Equals(Path.GetFullPath(path), Path.GetFullPath(chat), StringComparison.Ordinal);

    public ModelSource Open(string path) => ((IModelImporter)_gguf).Open(path);

    public ModelSource OpenHeader(string path) => ((IModelImporter)_gguf).OpenHeader(path);

    public IReadOnlyDictionary<string, string> FindPairedModels(string path)
    {
        PairedLookups++;
        return new Dictionary<string, string>(StringComparer.Ordinal)
        {
            [AuxiliaryRoles.SpeechGenerator] = generator,
            [AuxiliaryRoles.SpeechDecoder] = decoder,
        };
    }
}
