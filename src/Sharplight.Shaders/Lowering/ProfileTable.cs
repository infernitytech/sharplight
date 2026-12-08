using System.Text;

namespace Sharplight.Shaders.Lowering;

/// <summary>Formats the per-launch GPU timings of a profiled GPU segment.</summary>
internal static class ProfileTable
{
    /// <summary>Formats <paramref name="data"/> as a table, heaviest first.</summary>
    /// <param name="data">Total and shortest time in milliseconds and launch count, by launch kind.</param>
    /// <param name="top">Rows to list.</param>
    public static string Format(IReadOnlyDictionary<string, (double Ms, int Count, double MinMs)> data, int top)
    {
        double total = data.Values.Sum(v => v.Ms);
        var sb = new StringBuilder($"GPU time {total:F2} ms\n");
        foreach (var (k, v) in data.OrderByDescending(kv => kv.Value.Ms).Take(top))
        {
            sb.AppendLine($"{v.Ms,10:F3} ms {100 * v.Ms / total,5:F1}% {v.Count,6}x  min {v.MinMs * 1000,8:F1} us  {k}");
        }

        return sb.ToString();
    }
}
