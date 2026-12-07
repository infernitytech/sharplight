namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The summary check of <see cref="ChildTestRun"/> (#2161): a child that could not open the device skips its tests with
/// <c>Failed: 0</c>, which must fail the parent with the child's reason instead of passing.
/// </summary>
public sealed class ChildTestRunTests
{
    private const string Esc = "\u001b";

    [Fact]
    public void PassesWhenEveryCaseRan()
    {
        ChildTestRun.AssertSummary($"{Esc}[37m   Sharplight.Vulkan.Tests  Total: 2, Errors: 0, Failed: 0, Skipped: 0, Not Run: 0, Time: 1.0s\n", 2);
    }

    [Fact]
    public void FailsWithTheReasonWhenTheChildHadNoDevice()
    {
        string output = $"{Esc}[93m    Sharplight.Vulkan.Tests.AttentionInputBf16Tests.MatchesCpu [SKIP]\n"
            + $"{Esc}[0m{Esc}[37m      No usable cuda device: CUDA cuDevicePrimaryCtxRetain failed: out of memory (2)\n"
            + $"{Esc}[37m   Sharplight.Vulkan.Tests  Total: 1, Errors: 0, Failed: 0, Skipped: 1, Not Run: 0, Time: 0.3s\n";
        var e = Assert.ThrowsAny<Exception>(() => ChildTestRun.AssertSummary(output, 1));
        Assert.StartsWith("The child test run could not open the device under test", e.Message, StringComparison.Ordinal);
        Assert.Contains("No usable cuda device: CUDA cuDevicePrimaryCtxRetain failed: out of memory (2)", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void FailsOnFailedOrMissingCases()
    {
        Assert.ThrowsAny<Exception>(() => ChildTestRun.AssertSummary("Total: 2, Errors: 0, Failed: 1, Skipped: 0,", 2));
        Assert.ThrowsAny<Exception>(() => ChildTestRun.AssertSummary("Total: 0, Errors: 0, Failed: 0, Skipped: 0,", 2));
    }
}
