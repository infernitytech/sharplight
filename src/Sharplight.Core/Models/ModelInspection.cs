namespace Sharplight.Models;

/// <summary>
/// What an importer can tell about a model before it is opened (<see cref="IModelImporter.Inspect"/>): its architecture and how far it is
/// supported, the problems importing it would hit, its dimensions and stored weight types, and whether it is a model of its own at all.
/// Values the importer could not read (or that the source does not contain) are null or empty.
/// </summary>
public sealed record ModelInspection
{
    /// <summary>The <see cref="IModelImporter.Format"/> of the importer that inspected the model (<see cref="ModelFormats"/>).</summary>
    public required string Format { get; init; }

    /// <summary>The architecture name the files state (a GGUF <c>general.architecture</c>, a checkpoint's <c>model_type</c>), or null.</summary>
    public string? Architecture { get; init; }

    /// <summary>The model kind (<see cref="ModelKinds"/>) when the importer knows it from the files, or null.</summary>
    public string? Kind { get; init; }

    /// <summary>The text-recognition tasks the import writes (<c>name=prompt</c> entries, see <see cref="CanonicalKeys.RecognitionTasks"/>); empty for none.</summary>
    public IReadOnlyList<string> Tasks { get; init; } = [];

    /// <summary>How far the architecture is supported; null when it is not known (nothing named it, or the importer checks it only at import).</summary>
    public SupportLevel? Support { get; init; }

    /// <summary>The restriction of a <see cref="SupportLevel.Partial"/> architecture, or null.</summary>
    public string? SupportNote { get; init; }

    /// <summary>The quantization method of the weights (e.g. <c>awq</c>, <c>fp8</c>), or null for unquantized weights or formats that store a type per tensor.</summary>
    public string? Quantization { get; init; }

    /// <summary>Whether <see cref="Quantization"/> is read; null when it is null or a method this version does not know.</summary>
    public SupportLevel? QuantizationSupport { get; init; }

    /// <summary>Why importing would fail (the importer's messages, without a file path); empty when nothing was found.</summary>
    public IReadOnlyList<string> Problems { get; init; } = [];

    /// <summary>
    /// Every check the importer can run ran on what it read; false when a step needs data that was not there (e.g. a tensor table beyond the bytes
    /// read, or weight data), so an empty <see cref="Problems"/> does not prove the import succeeds.
    /// </summary>
    public bool IsComplete { get; init; }

    /// <summary>The stored weight types with the number of weights of each, when the whole weight table was read; null otherwise.</summary>
    public IReadOnlyList<WeightTypeCount>? WeightTypes { get; init; }

    /// <summary>The dimensions that size the model's KV cache, when the files state them; null otherwise.</summary>
    public ModelDimensions? Dimensions { get; init; }

    /// <summary>
    /// The auxiliary role the file plays beside a main model instead of being a model of its own (e.g. <c>mmproj</c> for a multimodal projector,
    /// <c>audio</c> for a chat audio tower), or null for a model.
    /// </summary>
    public string? CompanionRole { get; init; }

    /// <summary>The model is a speculative-decoding drafter (or holds only another model's draft layers): it loads next to the model it drafts for.</summary>
    public bool IsDraftModel { get; init; }

    /// <summary>Why the files cannot be read at all (e.g. a big-endian GGUF file), or null.</summary>
    public string? Unreadable { get; init; }

    /// <summary>Further facts worth showing (e.g. an ONNX model's opset imports), one sentence each; empty for none.</summary>
    public IReadOnlyList<string> Notes { get; init; } = [];
}
