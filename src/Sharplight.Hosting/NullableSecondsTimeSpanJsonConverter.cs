using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sharplight.Hosting;

/// <summary><see cref="SecondsTimeSpanJsonConverter"/> for optional spans (<c>null</c> stays null).</summary>
internal sealed class NullableSecondsTimeSpanJsonConverter : JsonConverter<TimeSpan?>
{
    private static readonly SecondsTimeSpanJsonConverter s_inner = new();

    public override bool HandleNull => true;

    public override TimeSpan? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        return reader.TokenType == JsonTokenType.Null ? null : s_inner.Read(ref reader, typeof(TimeSpan), options);
    }

    public override void Write(Utf8JsonWriter writer, TimeSpan? value, JsonSerializerOptions options)
    {
        if (value is { } span)
        {
            s_inner.Write(writer, span, options);
            return;
        }

        writer.WriteNullValue();
    }
}
