using System.Globalization;

namespace Sharplight.Hosting;

/// <summary>Time spans as written in hosting options: a number of seconds, a number with a unit (<c>ms</c>, <c>s</c>, <c>m</c>, <c>h</c>, <c>d</c>) or <c>hh:mm:ss</c>.</summary>
internal static class Duration
{
    /// <summary>Parses <paramref name="text"/> (<c>"300"</c>, <c>"1.5"</c>, <c>"500ms"</c>, <c>"90s"</c>, <c>"10m"</c>, <c>"1h"</c>, <c>"2d"</c>, <c>"00:10:00"</c>).</summary>
    /// <param name="text">The span.</param>
    /// <returns>The span.</returns>
    /// <exception cref="FormatException">The text is no span.</exception>
    public static TimeSpan Parse(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        var value = text.Trim();
        if (value.Contains(':', StringComparison.Ordinal))
        {
            return TimeSpan.TryParse(value, CultureInfo.InvariantCulture, out var span)
                ? span
                : throw new FormatException($"'{text}' is not a time span (expected seconds, a number with ms, s, m, h or d, or hh:mm:ss).");
        }

        (string Suffix, double Seconds)[] units = [("ms", 0.001), ("s", 1), ("m", 60), ("h", 3600), ("d", 86400)];
        double scale = 1;
        foreach (var (suffix, seconds) in units)
        {
            if (value.EndsWith(suffix, StringComparison.OrdinalIgnoreCase) && value.Length > suffix.Length
                && !(suffix == "s" && value.EndsWith("ms", StringComparison.OrdinalIgnoreCase)))
            {
                value = value[..^suffix.Length].TrimEnd();
                scale = seconds;
                break;
            }
        }

        if (!double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var number) || double.IsNaN(number) || double.IsInfinity(number))
        {
            throw new FormatException($"'{text}' is not a time span (expected seconds, a number with ms, s, m, h or d, or hh:mm:ss).");
        }

        return FromSeconds(number * scale);
    }

    /// <summary><paramref name="seconds"/> as a span (negative values are kept; callers treat zero or less as off).</summary>
    /// <param name="seconds">Seconds.</param>
    public static TimeSpan FromSeconds(double seconds) => TimeSpan.FromTicks((long)Math.Round(seconds * TimeSpan.TicksPerSecond));
}
