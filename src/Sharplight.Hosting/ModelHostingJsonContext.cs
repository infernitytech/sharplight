using System.Text.Json.Serialization;
using System.Text.Json;

namespace Sharplight.Hosting;

/// <summary>Source-generated JSON metadata of the hosting options file (unknown keys are errors, so that removed or misspelled keys do not pass silently).</summary>
[JsonSourceGenerationOptions(
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    PropertyNameCaseInsensitive = true,
    ReadCommentHandling = JsonCommentHandling.Skip,
    AllowTrailingCommas = true,
    WriteIndented = true,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow)]
[JsonSerializable(typeof(SharplightHostingOptions))]
internal sealed partial class ModelHostingJsonContext : JsonSerializerContext
{
}
