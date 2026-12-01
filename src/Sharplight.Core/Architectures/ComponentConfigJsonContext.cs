using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace Sharplight.Architectures;

/// <summary>Source-generated JSON metadata of the values <see cref="ComponentConfig.Element(JsonNode)"/> and its overloads serialize (trimming and NativeAOT safe).</summary>
[JsonSerializable(typeof(JsonNode))]
[JsonSerializable(typeof(string[]))]
[JsonSerializable(typeof(string))]
[JsonSerializable(typeof(int))]
internal sealed partial class ComponentConfigJsonContext : JsonSerializerContext;
