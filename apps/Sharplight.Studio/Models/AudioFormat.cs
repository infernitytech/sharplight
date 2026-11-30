using System.Globalization;

namespace Sharplight.Studio.Models;

/// <summary>Text forms of audio lengths.</summary>
internal static class AudioFormat
{
    /// <summary>A clip length: <c>3.2 s</c> below a minute, <c>2:05</c> up to an hour, <c>1:02:05</c> beyond.</summary>
    /// <param name="length">The length.</param>
    public static string Length(TimeSpan length)
    {
        if (length.TotalMinutes < 1)
        {
            return string.Create(CultureInfo.InvariantCulture, $"{length.TotalSeconds:0.0} s");
        }

        return length.TotalHours >= 1
            ? string.Create(CultureInfo.InvariantCulture, $"{(int)length.TotalHours}:{length.Minutes:00}:{length.Seconds:00}")
            : string.Create(CultureInfo.InvariantCulture, $"{length.Minutes}:{length.Seconds:00}");
    }

    /// <summary>A player clock: <c>0:05</c>, <c>12:40</c>, or <c>1:02:05</c> from an hour on (negative lengths read as zero).</summary>
    /// <param name="time">The position or length.</param>
    public static string Clock(TimeSpan time)
    {
        if (time < TimeSpan.Zero)
        {
            time = TimeSpan.Zero;
        }

        return time.TotalHours >= 1
            ? string.Create(CultureInfo.InvariantCulture, $"{(int)time.TotalHours}:{time.Minutes:00}:{time.Seconds:00}")
            : string.Create(CultureInfo.InvariantCulture, $"{(int)time.TotalMinutes}:{time.Seconds:00}");
    }
}
