using System.Diagnostics;
using System.Text.RegularExpressions;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Runs test methods of this assembly in a child process (switches that are read once per process, such as <c>SHARPLIGHT_*_BF16</c>) and
/// checks its summary.
/// </summary>
/// <remarks>
/// A child that cannot open the device under test skips its tests and still reports <c>Failed: 0</c>. Until #2161 the parents counted
/// that as a pass and then read the output files the child never wrote (<c>FileNotFoundException</c> in the 2026-12-07 cuda nightly,
/// while another process held 94 % of the GPU: the child's <c>cuDevicePrimaryCtxRetain</c> returned out of memory). Such a skip now
/// fails the parent with the child's reason, which the nightly runner files as a GPU placement OOM.
/// </remarks>
internal static partial class ChildTestRun
{
    /// <summary>
    /// Runs <paramref name="methods"/> of <paramref name="testClass"/> in a child test process with <paramref name="environment"/> added to
    /// this process's environment; asserts that it exits cleanly with <paramref name="total"/> test cases, none failed and none skipped
    /// for want of a device.
    /// </summary>
    public static void Run(Type testClass, IEnumerable<string> methods, IReadOnlyDictionary<string, string> environment, int total)
    {
        string host = Environment.ProcessPath ?? throw new InvalidOperationException("no process path");
        var info = new ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(host) == "dotnet")
        {
            info.ArgumentList.Add(testClass.Assembly.Location);
        }

        foreach (string method in methods)
        {
            info.ArgumentList.Add("-method");
            info.ArgumentList.Add($"{testClass.FullName}.{method}");
        }

        foreach (var (name, value) in environment)
        {
            info.Environment[name] = value;
        }

        using var process = Process.Start(info) ?? throw new InvalidOperationException("child test run did not start");
        var stderr = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        string output = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        Assert.True(process.ExitCode == 0, $"child run failed ({process.ExitCode}):\n{output}\n{stderr.Result}");
        AssertSummary(output, total);
    }

    /// <summary>Runs one test method (all its cases) in a child process; see <see cref="Run(Type, IEnumerable{string}, IReadOnlyDictionary{string, string}, int)"/>.</summary>
    public static void Run(Type testClass, string method, IReadOnlyDictionary<string, string> environment, int total)
        => Run(testClass, [method], environment, total);

    /// <summary>
    /// Checks a child run's console output: <paramref name="total"/> cases, none failed, and no case skipped because the child could not
    /// open the device the parent holds (that fails with the child's reason, for example an out-of-memory context creation).
    /// </summary>
    internal static void AssertSummary(string output, int total)
    {
        string plain = Ansi().Replace(output, "");
        var unavailable = plain.Split('\n').Select(l => l.Trim()).Where(l => l.StartsWith(Gpu.UnavailablePrefix, StringComparison.Ordinal)).Distinct().ToList();
        if (unavailable.Count > 0)
        {
            Assert.Fail($"The child test run could not open the device under test, so it skipped its tests (#2161): {string.Join("; ", unavailable)}\n{plain}");
        }

        Assert.Contains($"Total: {total},", plain);
        Assert.Contains("Failed: 0,", plain);
    }

    [GeneratedRegex(@"\x1b\[[0-9;]*m")]
    private static partial Regex Ansi();
}
