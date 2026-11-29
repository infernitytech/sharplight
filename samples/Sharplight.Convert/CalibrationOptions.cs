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

    /// <summary><c>--device provider:index</c>: where the calibration pass runs (default <c>cpu:0</c>).</summary>
    public static Option<string> Device()
    {
        var option = new Option<string>("--device")
        {
            Description = "Device the calibration pass runs on, as provider:index (cpu:0, cuda:0, vulkan:0). GPUs sum the statistics on the device.",
            HelpName = "provider:index",
            DefaultValueFactory = _ => "cpu:0",
        };
        option.Validators.Add(result =>
        {
            if (!DeviceSpec.TryParse(result.GetValueOrDefault<string>() ?? "", out _))
            {
                result.AddError("--device expects provider:index, e.g. cuda:0.");
            }
        });
        return option;
    }

    /// <summary>The parsed <see cref="Device"/> value.</summary>
    public static DeviceSpec DeviceOf(ParseResult parseResult, Option<string> option)
        => DeviceSpec.TryParse(parseResult.GetValue(option) ?? "cpu:0", out var spec) ? spec : new DeviceSpec("cpu", 0);

    /// <param name="shortAlias">Whether <c>-t</c> names it too (not in <c>quantize</c>, where it is the type).</param>
    public static Option<int> Threads(bool shortAlias) => new("--threads", shortAlias ? ["-t"] : [])
    {
        Description = "CPU threads (default: all; CPU device only).",
        HelpName = "N",
    };
}
