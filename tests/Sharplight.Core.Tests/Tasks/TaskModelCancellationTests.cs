using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Core.Tests.Tasks;

/// <summary>Cancellation of a model's load and compilations (#638): <see cref="TaskLoadOptions.CancellationToken"/>, <see cref="TaskModel.CancellationToken"/>.</summary>
public class TaskModelCancellationTests
{
    [Fact]
    public void ModelToken_FollowsTheOptionsToken()
    {
        using var abandon = new CancellationTokenSource();
        using var model = TaskClientProviderTests.ModelWith(new TaskLoadOptions { CancellationToken = abandon.Token }, "automatic-speech-recognition", "test");
        Assert.True(model.CancellationToken.CanBeCanceled);
        Assert.False(model.CancellationToken.IsCancellationRequested);
        abandon.Cancel();
        Assert.True(model.CancellationToken.IsCancellationRequested);
    }

    [Fact]
    public void Compile_OfAnAbandonedModel_ThrowsOperationCanceled()
    {
        using var abandon = new CancellationTokenSource();
        abandon.Cancel();
        using var model = TaskClientProviderTests.ModelWith(new TaskLoadOptions { CancellationToken = abandon.Token }, "automatic-speech-recognition", "test");
        Assert.ThrowsAny<OperationCanceledException>(() => model.CompileComponent("model"));
    }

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
