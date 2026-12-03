using System.Text;
using Sharplight.Models;
using Sharplight.Studio.Services.Compatibility;

namespace Sharplight.Studio.Services.Hub;

/// <summary>Turns what can be read of a model before downloading it into a <see cref="ModelShape"/>.</summary>
internal static class ModelShapeReader
{
    /// <summary>The shape of an importer's dimensions (null when the layer count is missing).</summary>
    /// <param name="dimensions">The dimensions (<see cref="ModelInspection.Dimensions"/>), or null.</param>
    public static ModelShape? FromDimensions(ModelDimensions? dimensions)
        => dimensions?.Layers is null ? null
            : new ModelShape(dimensions.Layers, dimensions.AttentionHeads, dimensions.KeyValueHeads, dimensions.HiddenSize, dimensions.KeyLength,
                dimensions.ValueLength, dimensions.ContextLength, dimensions.VocabularySize, dimensions.KvLoraRank, dimensions.RopeDimension);

    /// <summary>The shape a Hugging Face <c>config.json</c> states (null when it is not one or has no layer count).</summary>
    /// <param name="json">The file's text.</param>
    public static ModelShape? FromConfig(string json)
        => FromDimensions(ModelInspections.InspectAs(ModelFormats.Safetensors,
            ModelInspectionSource.FromFiles(new Dictionary<string, ReadOnlyMemory<byte>> { ["config.json"] = Encoding.UTF8.GetBytes(json) }))?.Dimensions);
}
