using System.Text.Json;

namespace Sharplight.Bench.GraphStats;

/// <summary>Shared serializer options.</summary>
internal static class Json
{
    /// <summary>Case-insensitive reads, camelCase indented writes.</summary>
    public static readonly JsonSerializerOptions Options = new(JsonSerializerDefaults.Web) { WriteIndented = true };
}
