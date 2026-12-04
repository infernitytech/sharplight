using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sharplight.FeedTool;

/// <summary>JSON metadata of the overlay and feed definition files.</summary>
[JsonSourceGenerationOptions(
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    ReadCommentHandling = JsonCommentHandling.Skip,
    AllowTrailingCommas = true)]
[JsonSerializable(typeof(FeedOverlay))]
[JsonSerializable(typeof(FeedDefinition))]
internal sealed partial class FeedToolJsonContext : JsonSerializerContext
{
}
