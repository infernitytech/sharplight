using System.CommandLine;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Samples;
using Sharplight.Tasks;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// The typed load options of #493 where loads are configured (#497): hosting JSON (<see cref="HostedModelTuning"/>, <see cref="HostedModelOptions"/>,
/// <see cref="SharplightHostingOptions.CpuThreads"/>) and the command-line tools (<see cref="RuntimeOptionSet"/>).
/// </summary>
public sealed class TypedLoadOptionTests
{
    [Fact]
    public void HostingJson_ReadsMergesAndWritesTheTypedOptions()
    {
        var plain = HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning());
        Assert.Equal(MatrixPrecision.Strict, plain.MatrixPrecision);
        Assert.Null(plain.Experts.ReadDepth);
        Assert.Equal(1, plain.Experts.PredictionLayers);

        var options = ModelHostingJson.Parse("""
            {
              "cpuThreads": 12,
              "defaults": { "matrixPrecision": "fast", "experts": { "readDepth": 48, "predictionLayers": 2 } },
              "models": [
                { "name": "a", "path": "/a.slm" },
                { "name": "b", "path": "/b.slm", "matrixPrecision": "Full", "experts": { "readDepth": 4, "predictionLayers": 0 } },
              ],
            }
            """);
        Assert.Equal(12, options.CpuThreads);
        var a = HostedModelSettings.Resolve(options.Models[0], options.Defaults);
        var b = HostedModelSettings.Resolve(options.Models[1], options.Defaults);
        Assert.Equal((MatrixPrecision.Fast, 48, 2), (a.MatrixPrecision, a.Experts.ReadDepth, a.Experts.PredictionLayers));
        Assert.Equal((MatrixPrecision.Full, 4, 0), (b.MatrixPrecision, b.Experts.ReadDepth, b.Experts.PredictionLayers));

        var again = ModelHostingJson.Parse(ModelHostingJson.Serialize(options));
        Assert.Equal(12, again.CpuThreads);
        Assert.Equal(MatrixPrecision.Fast, again.Defaults.MatrixPrecision);
        Assert.Equal(48, again.Defaults.Experts!.ReadDepth);
        Assert.Equal(2, again.Defaults.Experts!.PredictionLayers);
        Assert.Equal(MatrixPrecision.Full, again.Models[1].MatrixPrecision);
        Assert.Null(again.Models[0].MatrixPrecision);
        Assert.Null(again.Models[0].Experts?.PredictionLayers);

        var target = new SharplightHostingOptions();
        ModelHostingJson.CopyTo(options, target);
        Assert.Equal(12, target.CpuThreads);
    }

    /// <summary>#1966: <c>performance</c> overrides merge member by member (model over defaults), unset members stay the engine's choice.</summary>
    [Fact]
    public void HostingJson_ReadsMergesAndWritesPerformanceOverrides()
    {
        Assert.Same(PerformanceOptions.Default, HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning()).Performance);

        var options = ModelHostingJson.Parse("""
            {
              "defaults": { "performance": { "bf16ResidualStream": false, "fusedAttentionGate": false, "f16RerankerAttention": false } },
              "models": [
                { "name": "a", "path": "/a.slm" },
                { "name": "b", "path": "/b.slm", "performance": { "bf16ResidualStream": true, "bf16ProjectionOutputs": false, "bf16ConvWindows": true, "quantizedDenoiserActivations": true } },
              ],
            }
            """);
        var a = HostedModelSettings.Resolve(options.Models[0], options.Defaults).Performance;
        var b = HostedModelSettings.Resolve(options.Models[1], options.Defaults).Performance;
        Assert.Equal(new PerformanceOptions { Bf16ResidualStream = false, FusedAttentionGate = false, F16RerankerAttention = false }, a);
        Assert.Equal(new PerformanceOptions { Bf16ResidualStream = true, Bf16ProjectionOutputs = false, FusedAttentionGate = false, F16RerankerAttention = false, Bf16ConvWindows = true, QuantizedDenoiserActivations = true }, b);

        var again = ModelHostingJson.Parse(ModelHostingJson.Serialize(options));
        Assert.False(again.Defaults.Performance!.Bf16ResidualStream);
        Assert.Null(again.Defaults.Performance!.Bf16GatedActivations);
        Assert.Null(again.Models[0].Performance);
        Assert.False(again.Models[1].Performance!.Bf16ProjectionOutputs);
    }

    [Fact]
    public void HostingJson_ReadsMergesAndWritesPackageGraphs()
    {
        Assert.Equal(PackageGraphs.Auto, HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning()).PackageGraphs);

        var options = ModelHostingJson.Parse("""
            {
              "defaults": { "packageGraphs": "stored" },
              "models": [
                { "name": "a", "path": "/a.slm" },
                { "name": "b", "path": "/b.slm", "packageGraphs": "Rebuild" },
              ],
            }
            """);
        Assert.Equal(PackageGraphs.Stored, HostedModelSettings.Resolve(options.Models[0], options.Defaults).PackageGraphs);
        Assert.Equal(PackageGraphs.Rebuild, HostedModelSettings.Resolve(options.Models[1], options.Defaults).PackageGraphs);

        var again = ModelHostingJson.Parse(ModelHostingJson.Serialize(options));
        Assert.Equal(PackageGraphs.Stored, again.Defaults.PackageGraphs);
        Assert.Null(again.Models[0].PackageGraphs);
        Assert.Equal(PackageGraphs.Rebuild, again.Models[1].PackageGraphs);

        Assert.ThrowsAny<Exception>(() => ModelHostingJson.Parse("""{ "defaults": { "packageGraphs": "sometimes" } }"""));
    }

    /// <summary><see cref="ExpertOptions.ReproducibleDecode"/> (#1411): hosting JSON <c>experts.reproducibleDecode</c> and <c>--reproducible-decode on|off</c>.</summary>
    [Fact]
    public void ReproducibleDecode_ReadFromHostingJsonAndTheCommandLine()
    {
        Assert.False(HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning()).Experts.ReproducibleDecode);
        var options = ModelHostingJson.Parse("""
            {
              "defaults": { "experts": { "reproducibleDecode": true } },
              "models": [
                { "name": "a", "path": "/a.slm" },
                { "name": "b", "path": "/b.slm", "experts": { "reproducibleDecode": false } },
              ],
            }
            """);
        Assert.True(HostedModelSettings.Resolve(options.Models[0], options.Defaults).Experts.ReproducibleDecode);
        Assert.False(HostedModelSettings.Resolve(options.Models[1], options.Defaults).Experts.ReproducibleDecode);
        var again = ModelHostingJson.Parse(ModelHostingJson.Serialize(options));
        Assert.True(again.Defaults.Experts!.ReproducibleDecode);
        Assert.False(again.Models[1].Experts!.ReproducibleDecode);

        var (on, onResult) = Parse("--reproducible-decode", "on");
        Assert.Empty(onResult.Errors);
        Assert.True(on.Read(onResult).ReproducibleDecode);
        var (off, offResult) = Parse("--reproducible-decode", "off");
        Assert.False(off.Read(offResult).ReproducibleDecode);
        var (unset, unsetResult) = Parse();
        Assert.Null(unset.Read(unsetResult).ReproducibleDecode);
    }

    /// <summary><see cref="Llm.LlmLoadOptions.BatchInvariant"/> (#1453): hosting JSON <c>batchInvariant</c> and <c>--batch-invariant on|off</c>.</summary>
    [Fact]
    public void BatchInvariant_ReadFromHostingJsonAndTheCommandLine()
    {
        Assert.False(HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning()).BatchInvariant);
        var options = ModelHostingJson.Parse("""
            {
              "defaults": { "batchInvariant": true },
              "models": [
                { "name": "a", "path": "/a.slm" },
                { "name": "b", "path": "/b.slm", "batchInvariant": false },
              ],
            }
            """);
        Assert.True(HostedModelSettings.Resolve(options.Models[0], options.Defaults).BatchInvariant);
        Assert.False(HostedModelSettings.Resolve(options.Models[1], options.Defaults).BatchInvariant);
        var again = ModelHostingJson.Parse(ModelHostingJson.Serialize(options));
        Assert.True(again.Defaults.BatchInvariant);
        Assert.False(again.Models[1].BatchInvariant);

        var (on, onResult) = Parse("--batch-invariant", "on");
        Assert.Empty(onResult.Errors);
        Assert.True(on.Read(onResult).BatchInvariant);
        var (off, offResult) = Parse("--batch-invariant", "off");
        Assert.False(off.Read(offResult).BatchInvariant);
        var (unset, unsetResult) = Parse();
        Assert.Null(unset.Read(unsetResult).BatchInvariant);
    }

    /// <summary>The performance options (#1966): <c>--bf16-residual</c> and friends parse to bool?, unset ones stay null.</summary>
    [Fact]
    public void PerformanceOptions_ReadFromTheCommandLine()
    {
        var (set, setResult) = Parse("--bf16-residual", "off", "--fused-attention-gate", "on", "--f16-reranker-attention", "off", "--bf16-conv-windows", "on",
            "--quantized-denoiser-activations", "on");
        Assert.Empty(setResult.Errors);
        var runtime = set.Read(setResult);
        Assert.False(runtime.Bf16Residual);
        Assert.True(runtime.FusedAttentionGate);
        Assert.False(runtime.F16RerankerAttention);
        Assert.True(runtime.Bf16ConvWindows);
        Assert.True(runtime.QuantizedDenoiserActivations);
        Assert.Null(runtime.Bf16GatedActivations);
        Assert.Null(runtime.Bf16ProjectionOutputs);

        var merged = runtime.Performance(new PerformanceOptions { Bf16ResidualStream = true, Bf16GatedActivations = true });
        Assert.False(merged.Bf16ResidualStream);
        Assert.True(merged.FusedAttentionGate);
        Assert.False(merged.F16RerankerAttention);
        Assert.True(merged.Bf16ConvWindows);
        Assert.True(merged.QuantizedDenoiserActivations);
        Assert.True(merged.Bf16GatedActivations);
        Assert.Null(merged.Bf16ProjectionOutputs);

        var (gated, gatedResult) = Parse("--bf16-gated-activations", "on", "--bf16-projection-outputs", "off");
        Assert.Empty(gatedResult.Errors);
        var gatedRuntime = gated.Read(gatedResult);
        Assert.True(gatedRuntime.Bf16GatedActivations);
        Assert.False(gatedRuntime.Bf16ProjectionOutputs);

        var (unset, unsetResult) = Parse();
        var none = unset.Read(unsetResult);
        Assert.Null(none.Bf16Residual);
        Assert.Null(none.Bf16GatedActivations);
        Assert.Null(none.Bf16ProjectionOutputs);
        Assert.Null(none.FusedAttentionGate);
        Assert.Null(none.F16RerankerAttention);
        Assert.Null(none.Bf16ConvWindows);
        Assert.Null(none.QuantizedDenoiserActivations);
        Assert.Equal(PerformanceOptions.Default, none.Performance());
    }

    [Theory]
    [InlineData("readDepth", 0)]
    [InlineData("predictionLayers", 3)]
    [InlineData("predictionLayers", -1)]
    public void HostingJson_RejectsOutOfRangeExpertSettings(string key, int value)
    {
        var options = ModelHostingJson.Parse($$"""{ "models": [ { "name": "a", "path": "/a.slm", "experts": { "{{key}}": {{value}} } } ] }""");
        Assert.Throws<ArgumentException>(() => HostedModelSettings.Resolve(options.Models[0], options.Defaults));
    }

    [Fact]
    public void CommandLine_ReadsTheTypedOptions()
    {
        var (options, result) = Parse("--threads", "6", "--matrix-precision", "full", "--expert-read-depth", "16", "--expert-predict", "2", "--segment-timing");
        Assert.Empty(result.Errors);
        var settings = options.Read(result);
        Assert.Equal(6, settings.Threads);
        Assert.Equal(MatrixPrecision.Full, settings.MatrixPrecision);
        Assert.Equal(16, settings.ExpertReadDepth);
        Assert.Equal(2, settings.ExpertPredictionLayers);
        Assert.True(settings.SegmentTiming);

        var (defaults, none) = Parse();
        var unset = defaults.Read(none);
        Assert.Null(unset.Threads);
        Assert.Null(unset.MatrixPrecision);
        Assert.Null(unset.ExpertReadDepth);
        Assert.Null(unset.ExpertPredictionLayers);
        Assert.False(unset.SegmentTiming);
        Assert.Null(unset.PackageGraphs);
        Assert.Null(unset.AudioFeatureExtraction);
    }

    [Fact]
    public void HostingJson_ReadsMergesAndWritesAudioFeatureExtraction()
    {
        // #819: TaskLoadOptions.AudioFeatureExtraction (#752 / #817) as audioFeatureExtraction in defaults and model entries.
        Assert.Equal(AudioFeatureExtraction.Auto,
            HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning()).AudioFeatureExtraction);
        var options = ModelHostingJson.Parse("""
            {
              "defaults": { "audioFeatureExtraction": "host" },
              "models": [
                { "name": "a", "path": "/a.slm", "kind": "task", "task": "speech-recognition" },
                { "name": "b", "path": "/b.slm", "kind": "task", "task": "speech-recognition", "audioFeatureExtraction": "Graph" },
              ],
            }
            """);
        Assert.Equal(AudioFeatureExtraction.Host, HostedModelSettings.Resolve(options.Models[0], options.Defaults).AudioFeatureExtraction);
        Assert.Equal(AudioFeatureExtraction.Graph, HostedModelSettings.Resolve(options.Models[1], options.Defaults).AudioFeatureExtraction);

        var again = ModelHostingJson.Parse(ModelHostingJson.Serialize(options));
        Assert.Equal(AudioFeatureExtraction.Host, again.Defaults.AudioFeatureExtraction);
        Assert.Null(again.Models[0].AudioFeatureExtraction);
        Assert.Equal(AudioFeatureExtraction.Graph, again.Models[1].AudioFeatureExtraction);

        Assert.ThrowsAny<Exception>(() => ModelHostingJson.Parse("""{ "defaults": { "audioFeatureExtraction": "gpu" } }"""));
    }

    [Theory]
    [InlineData("auto", AudioFeatureExtraction.Auto)]
    [InlineData("host", AudioFeatureExtraction.Host)]
    [InlineData("graph", AudioFeatureExtraction.Graph)]
    public void CommandLine_ReadsAudioFeatures(string value, AudioFeatureExtraction expected)
    {
        var (options, result) = Parse("--audio-features", value);
        Assert.Empty(result.Errors);
        Assert.Equal(expected, options.Read(result).AudioFeatureExtraction);
    }

    [Theory]
    [InlineData("auto", PackageGraphs.Auto)]
    [InlineData("stored", PackageGraphs.Stored)]
    [InlineData("rebuild", PackageGraphs.Rebuild)]
    public void CommandLine_ReadsPackageGraphs(string value, PackageGraphs expected)
    {
        var (options, result) = Parse("--package-graphs", value);
        Assert.Empty(result.Errors);
        Assert.Equal(expected, options.Read(result).PackageGraphs);
    }

    [Theory]
    [InlineData("--expert-predict", "3")]
    [InlineData("--matrix-precision", "tf32")]
    [InlineData("--package-graphs", "always")]
    [InlineData("--audio-features", "gpu")]
    [InlineData("--threads", "0")]
    [InlineData("--expert-read-depth", "0")]
    public void CommandLine_RejectsInvalidValues(string option, string value)
    {
        Assert.NotEmpty(Parse(option, value).Result.Errors);
    }

    private static (RuntimeOptionSet Options, ParseResult Result) Parse(params string[] args)
    {
        var options = new RuntimeOptionSet();
        var command = new RootCommand();
        options.AddTo(command);
        return (options, command.Parse(args));
    }
}
