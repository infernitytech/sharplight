using System.CommandLine;
using System.CommandLine.Parsing;
using System.Globalization;

namespace Sharplight.Samples;

/// <summary>Builds typed <c>System.CommandLine</c> options with the validation the samples share.</summary>
public static class OptionFactory
{
    /// <summary>The repeatable <c>--shape NAME=DIMxDIM...</c> option (<see cref="InputShapeParser"/>); every value must parse.</summary>
    /// <param name="description">The help text.</param>
    public static Option<string[]> InputShapes(string description)
    {
        var option = new Option<string[]>("--shape")
        {
            HelpName = "NAME=DIMxDIM...",
            Description = description,
            DefaultValueFactory = _ => [],
        };
        option.Validators.Add(result =>
        {
            foreach (var text in result.GetValueOrDefault<string[]>() ?? [])
            {
                if (!InputShapeParser.TryParse(text, out _, out _, out var error))
                {
                    result.AddError(error!);
                }
            }
        });
        return option;
    }

    /// <summary>An integer option that must be at least <paramref name="minimum"/>.</summary>
    public static Option<int> Integer(string name, string description, int defaultValue, int minimum = 1, string? helpName = null, params string[] aliases)
    {
        var option = new Option<int>(name, aliases)
        {
            Description = description,
            HelpName = helpName,
            DefaultValueFactory = _ => defaultValue,
        };
        option.Validators.Add(result =>
        {
            int value = result.GetValueOrDefault<int>();
            if (value < minimum)
            {
                result.AddError($"{name} must be at least {minimum} (got {value}).");
            }
        });
        return option;
    }

    /// <summary>An optional integer option (null when absent) that must be at least <paramref name="minimum"/>.</summary>
    public static Option<int?> OptionalInteger(string name, string description, int minimum = 1, string? helpName = null)
    {
        var option = new Option<int?>(name) { Description = description, HelpName = helpName };
        option.Validators.Add(result =>
        {
            int? value = result.GetValueOrDefault<int?>();
            if (value < minimum)
            {
                result.AddError($"{name} must be at least {minimum} (got {value}).");
            }
        });
        return option;
    }

    /// <summary>A floating-point option parsed with the invariant culture and a lower bound.</summary>
    public static Option<float> Single(string name, string description, float defaultValue, float minimum = 0f, string? helpName = null)
    {
        var option = new Option<float>(name)
        {
            Description = description,
            HelpName = helpName,
            DefaultValueFactory = _ => defaultValue,
            CustomParser = result => ParseSingle(result, name, minimum),
        };
        return option;
    }

    /// <summary>An option whose value is a comma-separated list; it may also be repeated, and all items are merged.</summary>
    public static Option<string[]> CommaSeparatedList(string name, string description, string helpName = "list")
    {
        return new Option<string[]>(name)
        {
            Description = description,
            HelpName = helpName,
            DefaultValueFactory = _ => [],
            CustomParser = result => Split(result.Tokens.Select(token => token.Value)),
        };
    }

    /// <summary>A memory-size option (<c>512M</c>, <c>1.5G</c>, ...) converted to bytes; null when absent unless <paramref name="defaultValue"/> is given.</summary>
    public static Option<long?> Size(string name, string description, string? defaultValue = null, string helpName = "size")
    {
        var option = new Option<long?>(name)
        {
            Description = description,
            HelpName = helpName,
            CustomParser = result => ParseSize(result, name),
        };
        if (defaultValue is not null)
        {
            option.DefaultValueFactory = _ => ByteSize.Parse(defaultValue);
        }

        return option;
    }

    /// <summary>Splits comma-separated items, trimming whitespace and dropping empty entries.</summary>
    public static string[] Split(IEnumerable<string> values)
    {
        return [.. values.SelectMany(value => value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))];
    }

    /// <summary>
    /// <c>--audio-features auto|host|graph</c>: where speech recognizers with a log-mel front end compute their features
    /// (<c>TaskLoadOptions.AudioFeatureExtraction</c>); read it with <see cref="ParseAudioFeatures"/>.
    /// </summary>
    public static Option<string> AudioFeatures()
    {
        var option = new Option<string>("--audio-features")
        {
            Description = "Where speech recognizers with a log-mel front end (Whisper, Parakeet, GigaAM, ...) compute their features: auto (default; "
                + "as a graph on the model's GPU when it is a CUDA device, otherwise on the host), host (on the CPU in double precision) or graph "
                + "(on the model's devices). Other models ignore it. The SHARPLIGHT_AUDIO_FEATURES toggle overrides it.",
            HelpName = "auto|host|graph",
        };
        option.AcceptOnlyFromAmong("auto", "host", "graph");
        return option;
    }

    /// <summary>
    /// <c>--warm-up on|off</c>: whether the load prepares the model's task clients (<c>TaskLoadOptions.WarmUp</c>: compile the graphs and run a
    /// short silent request, so the first request runs at warm speed); read it with <see cref="ParseOnOff"/>.
    /// </summary>
    public static Option<string> WarmUp()
    {
        var option = new Option<string>("--warm-up")
        {
            Description = "Prepare task clients (speech recognizers, ...) as part of the load: compile their graphs and run a short silent request "
                + "(on, default; the first request then runs at warm speed) or leave that to the first request (off; the load returns sooner). "
                + "The SHARPLIGHT_TASK_WARMUP toggle overrides it.",
            HelpName = "on|off",
        };
        option.AcceptOnlyFromAmong("on", "off");
        return option;
    }

    /// <summary>The value of an <c>on|off</c> option, or null when it was not given.</summary>
    public static bool? ParseOnOff(string? value)
    {
        return value is null ? null : value == "on";
    }

    /// <summary>The value of an <see cref="AudioFeatures"/> option, or null when it was not given.</summary>
    public static Tasks.AudioFeatureExtraction? ParseAudioFeatures(string? value)
    {
        return value is null ? null : Enum.Parse<Tasks.AudioFeatureExtraction>(value, ignoreCase: true);
    }

    private static float ParseSingle(ArgumentResult result, string name, float minimum)
    {
        var text = result.Tokens.Single().Value;
        if (!float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) || value < minimum)
        {
            result.AddError($"{name} expects a number >= {minimum.ToString(CultureInfo.InvariantCulture)}, got '{text}'.");
        }

        return value;
    }

    private static long? ParseSize(ArgumentResult result, string name)
    {
        var text = result.Tokens.Single().Value;
        try
        {
            return ByteSize.Parse(text);
        }
        catch (FormatException error)
        {
            result.AddError($"{name}: {error.Message}");
            return null;
        }
    }
}
