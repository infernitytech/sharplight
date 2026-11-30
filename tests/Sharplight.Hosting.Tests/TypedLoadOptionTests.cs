using System.CommandLine;
using Sharplight.Runtime;
using Sharplight.Samples;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// The typed load options of #493 where loads are configured (#497): hosting JSON (<see cref="HostedModelDefaults"/>, <see cref="HostedModelOptions"/>,
/// <see cref="ModelHostingOptions.CpuThreads"/>) and the command-line tools (<see cref="RuntimeOptionSet"/>).
/// </summary>
public sealed class TypedLoadOptionTests
{
    [Fact]
    public void HostingJson_ReadsMergesAndWritesTheTypedOptions()
    {
        var plain = HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelDefaults(), false);
        Assert.Equal(MatrixPrecision.Strict, plain.MatrixPrecision);
        Assert.Null(plain.ExpertReadDepth);
        Assert.Equal(1, plain.ExpertPredictionLayers);

        var options = ModelHostingJson.Parse("""
            {
              "cpuThreads": 12,
              "defaults": { "matrixPrecision": "fast", "expertReadDepth": 48, "expertPredictionLayers": 2 },
              "models": [
                { "name": "a", "path": "/a.slm" },
                { "name": "b", "path": "/b.slm", "matrixPrecision": "Full", "expertReadDepth": 4, "expertPredictionLayers": 0 },
              ],
            }
            """);
        Assert.Equal(12, options.CpuThreads);
        var a = HostedModelSettings.Resolve(options.Models[0], options.Defaults, false);
        var b = HostedModelSettings.Resolve(options.Models[1], options.Defaults, false);
        Assert.Equal((MatrixPrecision.Fast, 48, 2), (a.MatrixPrecision, a.ExpertReadDepth, a.ExpertPredictionLayers));
        Assert.Equal((MatrixPrecision.Full, 4, 0), (b.MatrixPrecision, b.ExpertReadDepth, b.ExpertPredictionLayers));

        var again = ModelHostingJson.Parse(ModelHostingJson.Serialize(options));
        Assert.Equal(12, again.CpuThreads);
        Assert.Equal(MatrixPrecision.Fast, again.Defaults.MatrixPrecision);
        Assert.Equal(48, again.Defaults.ExpertReadDepth);
        Assert.Equal(2, again.Defaults.ExpertPredictionLayers);
        Assert.Equal(MatrixPrecision.Full, again.Models[1].MatrixPrecision);
        Assert.Null(again.Models[0].MatrixPrecision);
        Assert.Null(again.Models[0].ExpertPredictionLayers);

        var target = new ModelHostingOptions();
        ModelHostingJson.CopyTo(options, target);
        Assert.Equal(12, target.CpuThreads);
    }

    [Theory]
    [InlineData("expertReadDepth", 0)]
    [InlineData("expertPredictionLayers", 3)]
    [InlineData("expertPredictionLayers", -1)]
    public void HostingJson_RejectsOutOfRangeExpertSettings(string key, int value)
    {
        var options = ModelHostingJson.Parse($$"""{ "models": [ { "name": "a", "path": "/a.slm", "{{key}}": {{value}} } ] }""");
        Assert.Throws<ArgumentException>(() => HostedModelSettings.Resolve(options.Models[0], options.Defaults, false));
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
    }

    [Theory]
    [InlineData("--expert-predict", "3")]
    [InlineData("--matrix-precision", "tf32")]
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
