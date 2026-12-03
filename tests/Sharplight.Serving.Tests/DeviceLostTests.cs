using System.Net;
using Microsoft.Extensions.AI;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A lost device (#668) reaches every request as <see cref="DeviceLostException"/> (running and waiting ones, and later submissions), and
/// the model host unloads the model, tells the device owner and loads it again on the next request.
/// </summary>
public sealed class DeviceLostTests
{
    private const long GiB = 1L << 30;

    private static GenerationRequest Req(string prompt, int max = 100) => new()
    {
        PromptTokens = T.Prompt(prompt), MaxTokens = max, Sampling = SamplingOptions.Greedy,
    };

    private static Action<int> LoseAfter(int steps) => attempt =>
    {
        if (attempt >= steps)
        {
            throw new DeviceLostException("fake GPU", "The driver reported VK_ERROR_DEVICE_LOST.");
        }
    };

    [Fact]
    public async Task RunningAndWaitingRequests_EndWithTheLoss_AndLaterOnesAreRejected()
    {
        var d = new FakeBatchDecoder(1);
        d.Script("a", loop: true);
        d.StepDelay = TimeSpan.FromMilliseconds(2);
        bool lose = false;
        d.Fault = _ =>
        {
            if (Volatile.Read(ref lose))
            {
                throw new AggregateException(new DeviceLostException("fake GPU", "The driver reported VK_ERROR_DEVICE_LOST."));
            }
        };
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var running = e.Submit(Req("first", 100000), TestContext.Current.CancellationToken);
        var waiting = e.Submit(Req("second"), TestContext.Current.CancellationToken);
        Assert.True(await T.WaitUntil(() => e.GetMetrics().ActiveSequences == 1));
        Assert.Null(e.DeviceLost);
        Volatile.Write(ref lose, true);

        foreach (var handle in new[] { running, waiting })
        {
            var r = await handle.CompleteAsync(TestContext.Current.CancellationToken).WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
            Assert.Equal(FinishReason.Error, r.Finish);
            Assert.Contains("VK_ERROR_DEVICE_LOST", r.Failure?.Message);
            Assert.IsType<DeviceLostException>(r.Failure);
        }

        Assert.NotNull(e.DeviceLost);
        var rejected = Assert.Throws<DeviceLostException>(() => e.Submit(Req("third"), TestContext.Current.CancellationToken));
        Assert.Same(e.DeviceLost, rejected.InnerException);
    }

    [Fact]
    public async Task OtherFailures_KeepTheEngineServing()
    {
        var d = new FakeBatchDecoder(1);
        d.Script("ok");
        bool fail = true;
        d.Fault = _ =>
        {
            if (fail)
            {
                throw new DeviceExecutionException("fake GPU", "command buffer failed");
            }
        };
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var failed = await e.Submit(Req("x"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.IsType<DeviceExecutionException>(failed.Failure);
        Assert.Null(e.DeviceLost);
        fail = false;
        Assert.Equal(FinishReason.Stop, (await e.Submit(Req("x"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken)).Finish);
    }

    [Fact]
    public async Task TheHost_ReloadsAModelWhoseDeviceWasLost_AndTellsTheDeviceOwner()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var loader = new FakeLoader(pool, 2 * GiB);
        var losses = new List<(string Model, DeviceLostException Lost)>();
        using var host = new ModelHost(new ModelHostOptions { ReserveBytes = 0, DeviceLost = (model, lost) => losses.Add((model, lost)) });
        host.Register(new ModelRegistration { Name = "a", Loader = loader });

        FakeLoaded first;
        using (var lease = await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken))
        {
            first = (FakeLoaded)lease.Model;
            first.Decoder.Fault = LoseAfter(0);
            var r = await first.Engine.Submit(Req("x"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
            Assert.IsType<DeviceLostException>(r.Failure);
            Assert.NotNull(first.DeviceLost);
        }

        using (var lease = await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken))
        {
            var second = (FakeLoaded)lease.Model;
            Assert.NotSame(first, second);
            Assert.True(first.Disposed);
            Assert.Equal(2, loader.Loads);
            var r = await second.Engine.Submit(Req("x"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
            Assert.Equal((FinishReason.Stop, "ok"), (r.Finish, r.Text));
        }

        var (model, loss) = Assert.Single(losses);
        Assert.Equal("a", model);
        Assert.Same(first.DeviceLost, loss);
        Assert.Equal(2 * GiB, pool.Ours);
    }

    [Fact]
    public async Task TheIdleSweep_UnloadsAModelWhoseDeviceWasLost()
    {
        var pool = new FakePool("gpu", 10 * GiB);
        var loader = new FakeLoader(pool, GiB);
        int losses = 0;
        using var host = new ModelHost(new ModelHostOptions { ReserveBytes = 0, DeviceLost = (_, _) => losses++ });
        host.Register(new ModelRegistration { Name = "a", Loader = loader, Pinned = true });
        using (var lease = await host.AcquireAsync("a", cancellationToken: TestContext.Current.CancellationToken))
        {
            var model = (FakeLoaded)lease.Model;
            model.Decoder.Fault = LoseAfter(0);
            await model.Engine.Submit(Req("x"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        }

        Assert.Equal(1, host.SweepIdle());
        Assert.Equal((ModelState.Unloaded, 1), (host.Get("a")!.State, losses));
        Assert.Contains("VK_ERROR_DEVICE_LOST", host.Get("a")!.Error);
        Assert.Equal(0, pool.Ours);
    }

    [Fact]
    public void TheChatClient_ThrowsTheLoss()
    {
        static ChatResponseUpdate Create(IList<AIContent> contents) => new(ChatRole.Assistant, contents);
        var lost = new DeviceLostException("fake GPU", "gone");
        var thrown = Assert.Throws<DeviceLostException>(() => Sharplight.Extensions.AI.ServingChatClient.ToUpdate(
            new ChatEvent(0, Finish: Sharplight.Llm.Serving.FinishReason.Error, Failure: lost), Create));
        Assert.Same(lost, thrown.InnerException);
    }

    [Fact]
    public async Task Http_ALostDeviceIsServiceUnavailable()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.Script("ok");
        h.Decoder.Fault = LoseAfter(0);
        const string body = """{"model":"fake-model","messages":[{"role":"user","content":"hi"}],"temperature":0}""";

        var (status, json) = await h.PostJson("/v1/chat/completions", body);
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Contains("VK_ERROR_DEVICE_LOST", json.GetProperty("error").GetProperty("message").GetString());

        // A loss during the generation carries the same code as one raised before it (#756: it was null on a real CUDA loss).
        Assert.Equal("device_lost", json.GetProperty("error").GetProperty("code").GetString());

        // The engine rejects later requests at once.
        (status, json) = await h.PostJson("/v1/chat/completions", body);
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Equal("device_lost", json.GetProperty("error").GetProperty("code").GetString());
    }
}
