using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sharplight.CatalogTool;

/// <summary>Source-generated JSON metadata for the documentation tables of the catalog file.</summary>
[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase, ReadCommentHandling = JsonCommentHandling.Skip)]
[JsonSerializable(typeof(List<CatalogDocSection>))]
[JsonSerializable(typeof(List<CatalogDocRow>))]
internal sealed partial class CatalogDocJsonContext : JsonSerializerContext
{
}
