using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sharplight.Hosting;

/// <summary>Reads a time span as a number of seconds or a string (<see cref="Duration.Parse"/>: <c>"90s"</c>, <c>"10m"</c>, <c>"00:10:00"</c>); writes seconds.</summary>
internal sealed class SecondsTimeSpanJsonConverter : JsonConverter<TimeSpan>
{
    public override TimeSpan Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Number)
        {
            return Duration.FromSeconds(reader.GetDouble());
        }

        try
        {
            return Duration.Parse(reader.GetString() ?? "");
        }
        catch (FormatException error)
        {
            throw new JsonException(error.Message, error);
        }
    }

    public override void Write(Utf8JsonWriter writer, TimeSpan value, JsonSerializerOptions options)
    {
        writer.WriteNumberValue(value.TotalSeconds);
    }
}
