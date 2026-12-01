using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace Sharplight.Import.Ultralytics;

/// <summary>Source-generated JSON metadata of the component configuration values <see cref="UltralyticsAdapter"/> writes (trimming and NativeAOT safe).</summary>
[JsonSerializable(typeof(JsonNode))]
[JsonSerializable(typeof(string[]))]
[JsonSerializable(typeof(int))]
internal sealed partial class UltralyticsJsonContext : JsonSerializerContext;
