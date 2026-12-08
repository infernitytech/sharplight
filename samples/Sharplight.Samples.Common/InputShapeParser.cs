using System.Globalization;

namespace Sharplight.Samples;

/// <summary>Parses <c>--shape name=-1x3x224x224</c> values (a negative dimension marks the batch axis, 0 an empty axis).</summary>
public static class InputShapeParser
{
    private const char NameSeparator = '=';
    private const char DimensionSeparator = 'x';

    /// <summary>Parses one value; on failure returns false and describes the problem in <paramref name="error"/>.</summary>
    /// <param name="text">The option value, <c>NAME=DIMxDIM...</c>.</param>
    /// <param name="name">The input name.</param>
    /// <param name="dimensions">The dimensions.</param>
    /// <param name="error">The problem when parsing failed, else <see langword="null"/>.</param>
    public static bool TryParse(string text, out string name, out long[] dimensions, out string? error)
    {
        name = "";
        dimensions = [];
        int separator = text.IndexOf(NameSeparator);
        if (separator <= 0)
        {
            error = $"--shape expects NAME=DIMxDIM..., got '{text}'.";
            return false;
        }

        var parsed = new List<long>();
        foreach (var part in text[(separator + 1)..].Split(DimensionSeparator))
        {
            if (!long.TryParse(part, NumberStyles.Integer, CultureInfo.InvariantCulture, out long dimension))
            {
                error = $"--shape '{text}': '{part}' is not an integer dimension.";
                return false;
            }

            parsed.Add(dimension);
        }

        name = text[..separator];
        dimensions = [.. parsed];
        error = null;
        return true;
    }

    /// <summary>The shapes of validated <c>--shape</c> values by input name (a later value for the same input wins).</summary>
    /// <param name="values">The option values, already validated (<see cref="OptionFactory.InputShapes"/>).</param>
    public static Dictionary<string, long[]> ParseAll(IEnumerable<string>? values)
    {
        var shapes = new Dictionary<string, long[]>(StringComparer.Ordinal);
        foreach (var text in values ?? [])
        {
            TryParse(text, out var name, out var dimensions, out _);
            shapes[name] = dimensions;
        }

        return shapes;
    }
}
