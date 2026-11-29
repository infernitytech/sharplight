using System.CommandLine;

namespace Sharplight.Convert;

/// <summary>The calibration options <c>imatrix</c> and <c>quantize --calibrate</c> share (<see cref="ImportanceCalibration"/>).</summary>
internal static class CalibrationOptions
{
    public static Option<int> Chunk() => new("--chunk", "-c")
    {
        Description = "Tokens per calibration chunk (llama-imatrix -c).",
        HelpName = "tokens",
        DefaultValueFactory = _ => 512,
    };

    public static Option<int> Chunks() => new("--chunks")
    {
        Description = "At most this many chunks (default: all the text holds).",
        HelpName = "N",
        DefaultValueFactory = _ => -1,
    };

    public static Option<bool> ProcessOutput() => new("--process-output")
    {
        Description = "Also collect the output head (and token embedding) products, as llama-imatrix --process-output.",
    };

    /// <param name="shortAlias">Whether <c>-t</c> names it too (not in <c>quantize</c>, where it is the type).</param>
    public static Option<int> Threads(bool shortAlias) => new("--threads", shortAlias ? ["-t"] : [])
    {
        Description = "CPU threads (default: all).",
        HelpName = "N",
    };
}
