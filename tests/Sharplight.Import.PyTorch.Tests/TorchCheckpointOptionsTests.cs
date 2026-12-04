using Xunit;

namespace Sharplight.Import.PyTorch.Tests;

public class TorchCheckpointOptionsTests
{
    /// <summary>Per-file settings go to a copy: the configured limits carry over and the configured value stays untouched.</summary>
    [Fact]
    public void CopyOf_KeepsLimitsAndIsIndependent()
    {
        var configured = new TorchCheckpointOptions { MaxPickleBytes = 1234, MaxObjects = 99, InertModulePrefixes = ["a."] };
        var copy = TorchCheckpointOptions.CopyOf(configured);
        copy.AllowPermuted = true;
        copy.StateDictKey = null;

        Assert.Equal(1234, copy.MaxPickleBytes);
        Assert.Equal(99, copy.MaxObjects);
        Assert.Equal(["a."], copy.InertModulePrefixes);
        Assert.False(configured.AllowPermuted);
        Assert.Equal("state_dict", configured.StateDictKey);
        Assert.Equal(new TorchCheckpointOptions().MaxObjects, TorchCheckpointOptions.CopyOf(null).MaxObjects);
    }

    /// <summary>The per-file builder (#1533): only the named settings change, prefixes are added without duplicates, limits stay.</summary>
    [Fact]
    public void With_AppliesPerFileSettings()
    {
        var configured = new TorchCheckpointOptions { MaxObjects = 99, InertModulePrefixes = ["a."] };

        var same = TorchCheckpointOptions.With(configured);
        Assert.NotSame(configured, same);
        Assert.Equal("state_dict", same.StateDictKey);
        Assert.False(same.AllowPermuted);
        Assert.Equal(99, same.MaxObjects);

        var voice = TorchCheckpointOptions.With(configured, allowPermuted: true, unwrapStateDict: false);
        Assert.True(voice.AllowPermuted);
        Assert.Null(voice.StateDictKey);

        var training = TorchCheckpointOptions.With(configured, stateDictKey: "model", inertModulePrefixes: ["a.", "b."]);
        Assert.Equal("model", training.StateDictKey);
        Assert.Equal(["a.", "b."], training.InertModulePrefixes);
        Assert.Equal(["a."], configured.InertModulePrefixes);
        Assert.Equal("state_dict", configured.StateDictKey);

        Assert.True(TorchCheckpointOptions.With(new TorchCheckpointOptions { AllowPermuted = true }).AllowPermuted);
        Assert.Equal(new TorchCheckpointOptions().MaxObjects, TorchCheckpointOptions.With(null).MaxObjects);
    }
}
