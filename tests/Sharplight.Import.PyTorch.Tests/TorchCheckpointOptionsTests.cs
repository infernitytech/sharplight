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
}
