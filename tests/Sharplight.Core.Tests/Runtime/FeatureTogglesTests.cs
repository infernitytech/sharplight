using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary>The process-wide feature toggles (#491): options objects set them, the environment is the fallback.</summary>
public sealed class FeatureTogglesTests
{
    [Fact]
    public void ParseAssignmentSplitsAtTheFirstEquals()
    {
        Assert.Equal(new("SHARPLIGHT_NO_DUAL", "1"), FeatureToggles.ParseAssignment("no_dual=1"));
        Assert.Equal(new("SHARPLIGHT_GEMM_MACROS", "A=1,B=2"), FeatureToggles.ParseAssignment("SHARPLIGHT_GEMM_MACROS=A=1,B=2"));
        Assert.Equal(new("SHARPLIGHT_X", ""), FeatureToggles.ParseAssignment("X="));
        Assert.All(["", "NO_DUAL", "=1", "NO DUAL=1", "A-B=1"], text => Assert.Throws<FormatException>(() => FeatureToggles.ParseAssignment(text)));
    }

    [Fact]
    public void ApplySetsAllTogglesOrNone()
    {
        string read = "SHARPLIGHT_TEST_" + Guid.NewGuid().ToString("N").ToUpperInvariant();
        string other = read + "_OTHER";
        Assert.Null(FeatureToggles.Read(read));
        Assert.Throws<InvalidOperationException>(() => FeatureToggles.Apply([new(other, "1"), new(read, "1")]));
        Assert.Null(FeatureToggles.Peek(other));
    }

    // Every test uses toggle names of its own: the registry is process-wide.
    private static string UniqueName() => $"SHARPLIGHT_TEST_TOGGLE_{Guid.NewGuid():N}".ToUpperInvariant();

    [Fact]
    public void NamesAreCaseInsensitiveAndThePrefixIsOptional()
    {
        Assert.Equal("SHARPLIGHT_NO_DUAL", FeatureToggles.Normalize("no_dual"));
        Assert.Equal("SHARPLIGHT_NO_DUAL", FeatureToggles.Normalize("SHARPLIGHT_NO_DUAL"));
        Assert.Equal("SHARPLIGHT_NO_DUAL", FeatureToggles.Normalize(" sharplight_no_dual "));
    }

    [Fact]
    public void TheEnvironmentIsTheFallbackAndCodeTakesPrecedence()
    {
        string name = UniqueName();
        Environment.SetEnvironmentVariable(name, "env");
        try
        {
            Assert.Equal("env", FeatureToggles.Peek(name));
            FeatureToggles.Set(name.ToLowerInvariant(), "code");
            Assert.Equal("code", FeatureToggles.Read(name));
            Assert.Equal("code", FeatureToggles.Configured[name]);
            Assert.Equal("code", FeatureToggles.InEffect[name]);
        }
        finally
        {
            Environment.SetEnvironmentVariable(name, null);
        }
    }

    [Fact]
    public void AnEmptyValueHidesTheEnvironmentVariable()
    {
        string name = UniqueName();
        Environment.SetEnvironmentVariable(name, "1");
        try
        {
            FeatureToggles.Set(name, "");
            Assert.Null(FeatureToggles.Peek(name));
            FeatureToggles.Set(name, null);
            Assert.Equal("1", FeatureToggles.Peek(name));
        }
        finally
        {
            Environment.SetEnvironmentVariable(name, null);
        }
    }

    [Fact]
    public void AToggleAlreadyReadCannotChangeButMaySetTheSameValue()
    {
        string name = UniqueName();
        FeatureToggles.Set(name, "1");
        Assert.Equal("1", FeatureToggles.Read(name));
        FeatureToggles.Set(name, "1");
        FeatureToggles.Apply(new Dictionary<string, string> { [name["SHARPLIGHT_".Length..]] = "1" });
        var error = Assert.Throws<InvalidOperationException>(() => FeatureToggles.Set(name, "0"));
        Assert.Contains(name, error.Message);
        Assert.Equal("1", FeatureToggles.Read(name));
    }

    [Fact]
    public void AToggleReadAsUnsetCannotBeSetAfterwards()
    {
        string name = UniqueName();
        Assert.Null(FeatureToggles.Read(name));
        FeatureToggles.Set(name, "");
        Assert.Throws<InvalidOperationException>(() => FeatureToggles.Set(name, "1"));
    }

    [Fact]
    public void PeekDoesNotRecordARead()
    {
        string name = UniqueName();
        Assert.Null(FeatureToggles.Peek(name));
        FeatureToggles.Set(name, "1");
        Assert.Equal("1", FeatureToggles.Read(name));
    }

    [Theory]
    [InlineData("1", true)]
    [InlineData("true", true)]
    [InlineData(" ON ", true)]
    [InlineData("yes", true)]
    [InlineData("0", false)]
    [InlineData("False", false)]
    [InlineData("off", false)]
    [InlineData("no", false)]
    [InlineData("2", null)]
    [InlineData("", null)]
    public void OnOffTogglesParseTheSameSpellingsEverywhere(string value, bool? expected)
    {
        string name = UniqueName();
        FeatureToggles.Set(name, value);
        Assert.Equal(expected, FeatureToggles.ReadBool(name));
        Assert.Equal(expected, FeatureToggles.ParseBool(value));
    }

    [Theory]
    [InlineData("12", 12)]
    [InlineData(" -3 ", -3)]
    [InlineData("off", null)]
    [InlineData("1.5", null)]
    [InlineData("", null)]
    public void IntegerTogglesIgnoreMalformedValues(string value, int? expected)
    {
        string name = UniqueName();
        FeatureToggles.Set(name, value);
        Assert.Equal(expected, FeatureToggles.ReadInt(name));
    }

    [Fact]
    public void NumberTogglesUseTheInvariantCulture()
    {
        string name = UniqueName();
        FeatureToggles.Set(name, "0.25");
        Assert.Equal(0.25, FeatureToggles.ReadDouble(name));
        string other = UniqueName();
        FeatureToggles.Set(other, "NaN");
        Assert.Null(FeatureToggles.ReadDouble(other));
    }
}
