using System.Reflection;

namespace Sharplight.Studio.Tests;

/// <summary>
/// <see cref="Program.Version"/> is the package version the update feed lists (the published-build smoke test compares the two), not the
/// informational version, whose prerelease form carries the commit as build metadata (#380).
/// </summary>
public sealed class StudioVersionTests
{
    [Fact]
    public void Version_IsThePackageVersionOfTheBuild()
    {
        var assembly = typeof(Program).Assembly;
        var packageVersion = assembly.GetCustomAttributes<AssemblyMetadataAttribute>().Single(m => m.Key == "PackageVersion").Value;
        var informational = assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()!.InformationalVersion;

        Assert.Equal(packageVersion, Program.Version);
        Assert.DoesNotContain("+", Program.Version);
        if (informational.Split('+')[0].Contains('-'))
        {
            // A prerelease: 0.4.339-alpha.g62fe109c71, the commit as part of the version.
            var commit = informational.Split('+')[1];
            Assert.EndsWith($".g{commit}", Program.Version);
        }
        else
        {
            // A public release: 0.4.5 with no commit.
            Assert.Equal(informational.Split('+')[0], Program.Version);
        }
    }
}
