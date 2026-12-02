using System.Globalization;

namespace Sharplight.Hosting.Recommendation;

/// <summary><c>1.5 GB</c>-style sizes (binary multiples, as Studio shows them) for recommendation texts.</summary>
internal static class SizeText
{
    private static readonly string[] s_units = ["B", "KB", "MB", "GB", "TB"];

    public static string Format(long bytes)
    {
        double value = Math.Max(0, bytes);
        int unit = 0;
        while (value >= 1024 && unit < s_units.Length - 1)
        {
            value /= 1024;
            unit++;
        }

        string format = unit == 0 || value >= 100 ? "F0" : "F1";
        return value.ToString(format, CultureInfo.InvariantCulture) + " " + s_units[unit];
    }
}
