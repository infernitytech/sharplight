using System.CommandLine;
using Sharplight.Runtime;
using Sharplight.Samples;

namespace Sharplight.Hosting.Tests;

/// <summary>The command-line tools' <c>--toggle NAME=VALUE</c> (<see cref="RuntimeOptionSet.Toggles"/>).</summary>
public sealed class ToggleOptionTests
{
    private static string NewName() => "TEST_" + Guid.NewGuid().ToString("N").ToUpperInvariant();

    private static (RuntimeOptionSet Options, ParseResult Result) Parse(params string[] args)
    {
        var options = new RuntimeOptionSet();
        var command = new RootCommand();
        options.AddTo(command);
        return (options, command.Parse(args));
    }

    [Fact]
    public void RepeatedTogglesAreSet()
    {
        string a = NewName();
        string b = NewName();
        var (options, result) = Parse("--toggle", a + "=0", "--toggle", b + "=x=1,y=2", "--toggle", $"sharplight_{a}=1");
        Assert.Empty(result.Errors);
        var settings = options.Read(result);
        Assert.Equal("1", FeatureToggles.Peek(a));
        Assert.Equal("x=1,y=2", FeatureToggles.Peek(b));
        Assert.Equal("1", settings.FeatureToggles!["SHARPLIGHT_" + a]);
    }

    [Fact]
    public void MalformedAndLateTogglesAreErrors()
    {
        Assert.NotEmpty(Parse("--toggle", "NO_DUAL").Result.Errors);
        string name = NewName();
        Assert.Null(FeatureToggles.Read(name));
        var (options, result) = Parse("--toggle", name + "=1");
        Assert.Throws<SampleException>(() => options.Read(result));
    }
}
