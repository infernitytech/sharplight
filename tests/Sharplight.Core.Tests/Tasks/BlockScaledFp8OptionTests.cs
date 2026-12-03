using Sharplight.Llm;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Core.Tests.Tasks;

/// <summary>
/// <see cref="DeviceFeatures.BlockScaledFp8"/> is on by default, and adding it to <see cref="TaskLoadOptions.DisabledFeatures"/> disables it for
/// the load's compilations (which is how the lowering keeps the f32-scale FP8 path).
/// </summary>
public class BlockScaledFp8OptionTests
{
    [Fact]
    public void OnByDefault()
    {
        Assert.DoesNotContain(DeviceFeatures.BlockScaledFp8, new TaskLoadOptions().DisabledFeatures);
        Assert.DoesNotContain(DeviceFeatures.BlockScaledFp8, new LlmLoadOptions().DisabledFeatures);
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_FP8_BLOCK_SCALED") is null)
        {
            Assert.DoesNotContain(DeviceFeatures.BlockScaledFp8, new LlmLoadOptions().CompileDisabledFeatures());
        }
    }

    [Fact]
    public void OptOutDisablesTheFeatureForCompilations()
    {
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_FP8_BLOCK_SCALED") is not null)
        {
            return;
        }

        var options = new LlmLoadOptions { DisabledFeatures = { DeviceFeatures.BlockScaledFp8, DeviceFeatures.MatrixF16 } };
        var disabled = options.CompileDisabledFeatures();
        Assert.Contains(DeviceFeatures.BlockScaledFp8, disabled);
        Assert.Contains(DeviceFeatures.MatrixF16, disabled);

        var effective = DeviceFeatures.Effective(new HashSet<string> { DeviceFeatures.BlockScaledFp8, DeviceFeatures.NativeGemmFp8 }, disabled);
        Assert.DoesNotContain(DeviceFeatures.BlockScaledFp8, effective);
        Assert.Contains(DeviceFeatures.NativeGemmFp8, effective);
    }
}
