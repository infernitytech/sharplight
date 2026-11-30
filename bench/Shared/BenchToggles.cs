using Sharplight.Runtime;

namespace Sharplight.Bench;

/// <summary>
/// The <c>--toggle NAME=VALUE</c> option of the bench tools (linked as a source file by the bench projects): sets an engine feature toggle
/// (<see cref="FeatureToggles"/>), so A/B runs need no environment variables. Repeatable. The toggles are printed on stderr.
/// </summary>
internal static class BenchToggles
{
    /// <summary>Applies every <c>--toggle</c> of the command line and returns the other arguments; call it before a device opens.</summary>
    /// <param name="args">The command line.</param>
    public static string[] Take(string[] args)
    {
        var rest = new List<string>(args.Length);
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] != "--toggle")
            {
                rest.Add(args[i]);
                continue;
            }

            try
            {
                var (name, value) = FeatureToggles.ParseAssignment(++i < args.Length ? args[i] : "");
                FeatureToggles.Set(name, value);
                Console.Error.WriteLine($"toggle: {name}={value}");
            }
            catch (FormatException error)
            {
                Console.Error.WriteLine($"--toggle: {error.Message}");
                Environment.Exit(2);
            }
        }

        return [.. rest];
    }
}
