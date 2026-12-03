using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary>The typed device settings of <see cref="DeviceOptions"/> (#1091) override what a provider detected.</summary>
public sealed class DeviceOptionsTests
{
    [Fact]
    public void TheSubmissionBudgetOverridesTheDetectedOne()
    {
        Assert.Equal(12.5, new DeviceOptions { SubmissionBudget = TimeSpan.FromMilliseconds(12.5) }.ResolveSubmissionBudgetMs(250));
        Assert.Equal(0, new DeviceOptions { SubmissionBudget = TimeSpan.Zero }.ResolveSubmissionBudgetMs(250));
        Assert.Equal(0, new DeviceOptions { SubmissionBudget = TimeSpan.FromMilliseconds(-1) }.ResolveSubmissionBudgetMs(250));
    }

    [Fact]
    public void TheConcurrentWorkgroupsOverrideTheDetectedOnes()
    {
        Assert.Equal(64, new DeviceOptions { ConcurrentWorkgroups = 64 }.ResolveConcurrentWorkgroups(1024));
        Assert.Equal(0, new DeviceOptions { ConcurrentWorkgroups = -5 }.ResolveConcurrentWorkgroups(1024));
    }

    [Fact]
    public void DisabledFeaturesAreCaseInsensitive()
    {
        var options = new DeviceOptions();
        options.DisabledFeatures.Add(DeviceFeatures.IntDot.ToUpperInvariant());
        Assert.Contains(DeviceFeatures.IntDot, options.DisabledFeatures);
        Assert.Contains(DeviceFeatures.IntDot, new Sharplight.Tasks.TaskLoadOptions { DisabledFeatures = { DeviceFeatures.IntDot.ToUpperInvariant() } }.DisabledFeatures);
    }
}
