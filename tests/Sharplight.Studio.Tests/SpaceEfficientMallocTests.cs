using System.Xml.Linq;
using Sharplight.Launch;

namespace Sharplight.Studio.Tests;

/// <summary>macOS: Studio and the CLI start with <c>MallocSpaceEfficient=1</c> unless the environment chose a malloc policy (#902).</summary>
public sealed class SpaceEfficientMallocTests
{
    [Theory]
    [InlineData(null, null, true)]
    [InlineData("1", null, false)]
    [InlineData("0", null, false)]
    [InlineData("", null, false)]
    [InlineData(null, "0", false)]
    [InlineData(null, "1", false)]
    public void RelaunchesOnlyWhenNoMallocVariableIsSet(string? spaceEfficient, string? largeCache, bool expected)
    {
        var environment = new Dictionary<string, string?>
        {
            [SpaceEfficientMalloc.Variable] = spaceEfficient,
            [SpaceEfficientMalloc.LargeCacheVariable] = largeCache,
        };

        Assert.Equal(expected, SpaceEfficientMalloc.ShouldRelaunch(name => environment.GetValueOrDefault(name)));
    }

    [Fact]
    public void TheAppBundleSetsTheVariableForLaunchServices()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, "Sharplight.slnx")))
        {
            directory = directory.Parent;
        }

        Assert.NotNull(directory);
        var plist = XDocument.Load(Path.Combine(directory.FullName, "packaging", "macos", "Info.plist"));
        var entries = plist.Root!.Element("dict")!.Elements().ToList();
        var key = entries.FindIndex(e => e.Name == "key" && e.Value == "LSEnvironment");
        Assert.True(key >= 0, "Info.plist has no LSEnvironment");
        var environment = entries[key + 1].Elements().ToList();
        var variable = environment.FindIndex(e => e.Name == "key" && e.Value == SpaceEfficientMalloc.Variable);
        Assert.True(variable >= 0, "LSEnvironment does not set MallocSpaceEfficient");
        Assert.Equal("1", environment[variable + 1].Value);
    }
}
