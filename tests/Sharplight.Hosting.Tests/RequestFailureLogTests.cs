using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving;

namespace Sharplight.Hosting.Tests;

/// <summary>Which finished requests the host logs: those without an answer (#660).</summary>
public sealed class RequestFailureLogTests
{
    private static string? Line(FinishReason finish, int completion, string? error = null)
        => ChatModelLoaderFactory.FailureLine("m", new FinishedRequest(7, null, finish, new GenerationUsage(12, completion, 0), default!, error));

    [Fact]
    public void FailuresAndEmptyAnswersAreLogged()
    {
        Assert.Contains("request 7 failed (Error, 12 prompt tokens, 3 completion tokens): boom", Line(FinishReason.Error, 3, "boom"));
        Assert.Contains("timed out", Line(FinishReason.Timeout, 3));
        Assert.Contains("ended without a token", Line(FinishReason.Stop, 0));
        Assert.Null(Line(FinishReason.Stop, 1));
        Assert.Null(Line(FinishReason.Length, 5));
        Assert.Null(Line(FinishReason.Cancelled, 0));
    }
}
