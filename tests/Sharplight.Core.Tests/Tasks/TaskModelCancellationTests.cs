using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Core.Tests.Tasks;

/// <summary>Cancellation of a model's load and compilations (#638): the token linking (the model token itself is covered in the CPU suite, <c>RequestCompileCancellationTests</c>).</summary>
public class TaskModelCancellationTests
{
    [Fact]
    public void LinkedCancellation_IsCancelledByEitherToken_AndAvoidsASourceWhenOneCannotCancel()
    {
        using var first = new CancellationTokenSource();
        using var second = new CancellationTokenSource();
        using (var none = LinkedCancellation.Of(CancellationToken.None, CancellationToken.None))
        {
            Assert.False(none.Token.CanBeCanceled);
        }

        using (var single = LinkedCancellation.Of(CancellationToken.None, first.Token))
        {
            Assert.Equal(first.Token, single.Token);
        }

        using (var same = LinkedCancellation.Of(first.Token, first.Token))
        {
            Assert.Equal(first.Token, same.Token);
        }

        using var linked = LinkedCancellation.Of(first.Token, second.Token);
        Assert.NotEqual(first.Token, linked.Token);
        Assert.False(linked.Token.IsCancellationRequested);
        second.Cancel();
        Assert.True(linked.Token.IsCancellationRequested);
        Assert.False(first.IsCancellationRequested);
    }
}
