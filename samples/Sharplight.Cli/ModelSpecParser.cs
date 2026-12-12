using System.Globalization;
using Sharplight.Hosting;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Samples;
using Sharplight.Vision;

namespace Sharplight.Cli;

/// <summary>Parses the value of <c>--model</c>: <c>NAME=PATH[,key=value...]</c> into a hosted model.</summary>
internal static class ModelSpecParser
{
    private const char NameSeparator = '=';
    private const char SettingSeparator = ',';

    /// <exception cref="SampleException">The text is malformed or names an unknown setting.</exception>
    public static HostedModelOptions Parse(string text)
    {
        int separator = text.IndexOf(NameSeparator);
        if (separator <= 0)
        {
            throw new SampleException($"--model expects NAME=PATH[,key=value...], got '{text}'.");
        }

        var parts = text[(separator + 1)..].Split(SettingSeparator);
        var model = new HostedModelOptions { Name = text[..separator], Path = parts[0] };
        foreach (var setting in parts.Skip(1))
        {
            Apply(model, setting, text);
        }

        return model;
    }

    private static bool ParseOnOff(string value)
    {
        return value.ToLowerInvariant() switch
        {
            "on" or "true" => true,
            "off" or "false" => false,
            _ => throw new FormatException(value),
        };
    }

    private static void Apply(HostedModelOptions model, string setting, string fullText)
    {
        var keyValue = setting.Split(NameSeparator, 2);
        var key = keyValue[0].ToLowerInvariant();

        // A bare key such as "pin" means "pin=true".
        var value = keyValue.Length > 1 ? keyValue[1] : "true";
        try
        {
            switch (key)
            {
                case "ctx":
                    model.ContextLength = int.Parse(value, CultureInfo.InvariantCulture);
                    break;
                case "slots":
                    model.Slots = int.Parse(value, CultureInfo.InvariantCulture);
                    break;
                case "batch":
                    model.BatchTokens = int.Parse(value, CultureInfo.InvariantCulture);
                    break;
                case "max-seq":
                    model.MaxSequenceLength = int.Parse(value, CultureInfo.InvariantCulture);
                    break;
                case "device":
                    model.Device = value.Replace('+', ',');
                    break;
                case "mmproj":
                    model.Projector = value;
                    break;
                case "audio":
                    model.Auxiliary ??= new Dictionary<string, string>(StringComparer.Ordinal);
                    model.Auxiliary[AuxiliaryRoles.Audio] = value;
                    break;
                case "image-tokens":
                    model.ImageTokens = int.Parse(value, CultureInfo.InvariantCulture);
                    break;
                case "default-image-tokens":
                    model.DefaultImageTokens = int.Parse(value, CultureInfo.InvariantCulture);
                    break;
                case "template":
                    model.ChatTemplate = value;
                    break;
                case "lazy":
                    model.Lazy = bool.Parse(value);
                    break;
                case "pin":
                    model.Pinned = bool.Parse(value);
                    break;
                case "offload":
                    model.CpuOffload = bool.Parse(value);
                    break;
                case "precision":
                    model.MatrixPrecision = Enum.Parse<Runtime.MatrixPrecision>(value, ignoreCase: true);
                    break;
                case "batch-invariant":
                    model.BatchInvariant = value.ToLowerInvariant() switch
                    {
                        "on" or "true" => true,
                        "off" or "false" => false,
                        _ => throw new FormatException(value),
                    };
                    break;
                case "bf16-residual":
                    (model.Performance ??= new HostedPerformanceOptions()).Bf16ResidualStream = ParseOnOff(value);
                    break;
                case "bf16-gated-activations":
                    (model.Performance ??= new HostedPerformanceOptions()).Bf16GatedActivations = ParseOnOff(value);
                    break;
                case "bf16-projection-outputs":
                    (model.Performance ??= new HostedPerformanceOptions()).Bf16ProjectionOutputs = ParseOnOff(value);
                    break;
                case "fused-attention-gate":
                    (model.Performance ??= new HostedPerformanceOptions()).FusedAttentionGate = ParseOnOff(value);
                    break;
                case "f16-reranker-attention":
                    (model.Performance ??= new HostedPerformanceOptions()).F16RerankerAttention = ParseOnOff(value);
                    break;
                case "bf16-conv-windows":
                    (model.Performance ??= new HostedPerformanceOptions()).Bf16ConvWindows = ParseOnOff(value);
                    break;
                case "quantized-denoiser-activations":
                    (model.Performance ??= new HostedPerformanceOptions()).QuantizedDenoiserActivations = ParseOnOff(value);
                    break;
                case "package-graphs":
                    model.PackageGraphs = Enum.Parse<Models.PackageGraphs>(value, ignoreCase: true);
                    break;
                case "own-voice":
                    model.OwnVoice = bool.Parse(value);
                    break;
                case "first-audio-hold-ms":
                    model.SpokenFirstAudioHold = TimeSpan.FromMilliseconds(double.Parse(value, CultureInfo.InvariantCulture));
                    break;
                case "audio-features":
                    model.AudioFeatureExtraction = Enum.Parse<Tasks.AudioFeatureExtraction>(value, ignoreCase: true);
                    break;
                case "warm-up":
                    model.WarmUp = bool.Parse(value);
                    break;
                case "expert-read-depth":
                    (model.Experts ??= new()).ReadDepth = int.Parse(value, CultureInfo.InvariantCulture);
                    break;
                case "expert-predict":
                    (model.Experts ??= new()).PredictionLayers = int.Parse(value, CultureInfo.InvariantCulture);
                    break;
                case "idle":
                    model.IdleTimeout = TimeSpan.FromSeconds(double.Parse(value, CultureInfo.InvariantCulture));
                    break;
                case "kind":
                    model.Kind = value.Equals("task", StringComparison.OrdinalIgnoreCase) ? HostedModelKind.TaskModel : Enum.Parse<HostedModelKind>(value, ignoreCase: true);
                    break;
                case "task":
                    model.Kind = HostedModelKind.TaskModel;
                    model.Task = value;
                    break;
                default:
                    throw new SampleException($"Unknown model setting '{keyValue[0]}' in --model {fullText}.");
            }
        }
        catch (Exception error) when (error is FormatException or ArgumentException)
        {
            throw new SampleException($"Invalid value '{value}' for model setting '{key}' in --model {fullText}.");
        }
    }
}
