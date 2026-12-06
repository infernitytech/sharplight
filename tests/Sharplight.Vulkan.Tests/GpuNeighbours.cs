using System.Diagnostics;
using System.Text.RegularExpressions;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Lists other processes that hold a connection to the Apple GPU (#1861), for the benchmarks on the shared Mac mini. While another process
/// runs GPU work that fills the cores, each small dependent launch of a benchmark waits behind that work's workgroups. On the M6 a
/// 256-layer stack of 64-channel Conv1d matvecs then takes 14-19 instead of 3.2 µs per layer, for minutes if the other process is a test
/// suite. This is the second speed of #1046 / #1861. Saturating every CPU core costs these launches ~1.65x more (4.2 → 6.9 µs).
/// </summary>
/// <remarks>
/// The GPU clients come from <c>ioreg -c AGXDeviceUserClient</c> (no root needed). Only processes whose executable lies outside the system and
/// application folders count (dotnet, test hosts, bench tools, Python / PyTorch MPS, llama.cpp). WindowServer, the wallpaper and other system
/// clients also hold the GPU but stay idle while nobody uses the screen. The <c>Device Utilization %</c> statistic of <c>IOAccelerator</c> is no
/// substitute: it read 0 while a benchmark kept the GPU busy.
/// </remarks>
internal static class GpuNeighbours
{
    private static readonly Regex s_creator = new("\"IOUserClientCreator\" = \"pid (\\d+), ([^\"]*)\"", RegexOptions.Compiled);

    private static readonly string[] s_systemPrefixes = ["/System/", "/usr/", "/Library/", "/Applications/", "/sbin/", "/bin/"];

    /// <summary>
    /// Prints a <c>BENCH warning</c> line naming the other GPU processes on macOS (none elsewhere, or when there are none). The timings of a
    /// benchmark with such neighbours can be 2-6x too slow for small launches.
    /// </summary>
    public static void WarnIfShared()
    {
        var others = Find();
        if (others.Count > 0)
        {
            Console.WriteLine("BENCH warning: other processes use the GPU, small-launch timings can be 2-6x too slow (#1861): "
                + string.Join(", ", others.Select(o => $"pid {o.Pid} {o.Name}")));
        }
    }

    /// <summary>The other non-system processes with a GPU connection on macOS; empty elsewhere or when <c>ioreg</c> fails.</summary>
    public static IReadOnlyList<(int Pid, string Name)> Find()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return [];
        }

        try
        {
            string clients = Run("/usr/sbin/ioreg", "-r -c AGXDeviceUserClient -l");
            var pids = s_creator.Matches(clients).Select(m => int.Parse(m.Groups[1].Value)).Where(p => p != Environment.ProcessId).Distinct().ToList();
            if (pids.Count == 0)
            {
                return [];
            }

            // ps -o pid=,comm= gives the full executable path; processes that exited in between are simply missing.
            string table = Run("/bin/ps", "-o pid=,comm= -p " + string.Join(",", pids));
            var result = new List<(int, string)>();
            foreach (var line in table.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                int space = line.IndexOf(' ');
                if (space <= 0 || !int.TryParse(line.AsSpan(0, space), out int pid))
                {
                    continue;
                }

                string path = line[(space + 1)..].Trim();
                if (!s_systemPrefixes.Any(p => path.StartsWith(p, StringComparison.Ordinal)))
                {
                    result.Add((pid, Path.GetFileName(path)));
                }
            }

            return result;
        }
        catch (Exception e) when (e is System.ComponentModel.Win32Exception or InvalidOperationException or IOException)
        {
            return [];
        }
    }

    private static string Run(string file, string arguments)
    {
        using var process = Process.Start(new ProcessStartInfo(file, arguments) { RedirectStandardOutput = true, UseShellExecute = false })
            ?? throw new InvalidOperationException(file + " did not start");
        string output = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        return output;
    }
}
