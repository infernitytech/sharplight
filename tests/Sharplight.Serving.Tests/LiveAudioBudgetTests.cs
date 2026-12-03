using System.Net.WebSockets;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The audio quota of a live session (#1177): an admission hook attaches an <see cref="ILiveAudioBudget"/>, the conversation WebSocket reports its audio to it every
/// <see cref="AudioApiOptions.LiveAudioReportInterval"/> and ends with a <c>quota_exceeded</c> error and close 1008 once it says no; the usage reports what was metered.
/// </summary>
public sealed class LiveAudioBudgetTests : IAsyncLifetime
{
    private readonly FakeSpeechConversation _conversation = new("hosted");
    private readonly RecordingUsageObserver _usage = new();
    private readonly Budget _budget = new(TimeSpan.FromSeconds(0.4));
    private WebApplication _app = null!;
    private ModelHost _host = null!;

    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    public async ValueTask InitializeAsync()
    {
        _host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        _host.Register(new ModelRegistration
        {
            Name = "s2s",
            Loader = new FakeTaskLoader(HostedModelKind.TaskModel, () => new TaskClientInstance([_conversation], 0, HostedModelKind.TaskModel, ownsClients: false)),
        });
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSharplightServer(_host, o => o.ServeHostModels = true);
        builder.Services.AddSingleton(new AudioApiOptions { ConversationQueueTimeout = TimeSpan.Zero, LiveAudioReportInterval = TimeSpan.FromMilliseconds(50) });
        builder.Services.AddSingleton<IUsageObserver>(_usage);
        builder.Services.AddSingleton<IRequestAdmission>(new Admission(_budget));
        _app = builder.Build();
        _app.UseSharplightServer();
        _app.MapSharplightServer();
        await _app.StartAsync(Ct);
    }

    public async ValueTask DisposeAsync()
    {
        await _app.StopAsync();
        await _app.DisposeAsync();
        _host.Dispose();
    }

    [Fact]
    public async Task AUsedUpBudgetEndsTheConversationWithQuotaExceededAnd1008()
    {
        using var socket = await ConversationSocket.ConnectAsync(_app.GetTestServer(), "?model=s2s&chunk_frames=1&listen_after=0");
        await socket.ReceiveUntilAsync("session.created");
        var receiving = socket.DrainAsync();

        // 80 ms frames (echoed: 160 ms of audio each) every 40 ms, far more than the 0.4 s budget allows.
        for (int i = 0; i < 100 && !receiving.IsCompleted && socket.Socket.State == WebSocketState.Open; i++)
        {
            try
            {
                await socket.SendBinaryAsync(ConversationSocket.Pcm16(new float[1920]));
            }
            catch (Exception ex) when (ex is WebSocketException or IOException or ObjectDisposedException)
            {
                break;
            }

            await Task.Delay(40, Ct);
        }

        await receiving;
        Assert.Equal(WebSocketCloseStatus.PolicyViolation, socket.Socket.CloseStatus);
        var error = Assert.Single(socket.OfType("error")).GetProperty("error");
        Assert.Equal(("rate_limit_error", "quota_exceeded"), (error.GetProperty("type").GetString(), error.GetProperty("code").GetString()));
        Assert.Empty(socket.OfType("response.done"));

        // The budget saw at least its limit, what it saw is reported as metered, and the session's whole audio is in the usage.
        var usage = await UsageAsync();
        Assert.True(_budget.Consumed >= TimeSpan.FromSeconds(0.4), $"Consumed {_budget.Consumed}.");
        Assert.Equal(Math.Round(_budget.Consumed.TotalSeconds, 6), Math.Round(usage.MeteredAudioSeconds, 6));
        Assert.True(usage.InputAudioSeconds + usage.OutputAudioSeconds >= usage.MeteredAudioSeconds);
        Assert.True(usage.InputAudioSeconds < 4, $"Input {usage.InputAudioSeconds} s: the session ran past its budget.");
        Assert.Equal(200, usage.StatusCode);
    }

    [Fact]
    public async Task WithinTheBudgetTheConversationEndsNormally()
    {
        using var socket = await ConversationSocket.ConnectAsync(_app.GetTestServer(), "?model=s2s&chunk_frames=1&listen_after=0");
        await socket.ReceiveUntilAsync("session.created");
        await socket.SendBinaryAsync(ConversationSocket.Pcm16(new float[1920]));
        await Task.Delay(150, Ct);
        await socket.SendEventAsync("""{"type":"input_audio_buffer.end"}""");
        await socket.DrainAsync();

        Assert.Equal(WebSocketCloseStatus.NormalClosure, socket.Socket.CloseStatus);
        Assert.Empty(socket.OfType("error"));
        var usage = await UsageAsync();
        Assert.Equal((0.08, 0.08), (Math.Round(usage.InputAudioSeconds, 3), Math.Round(usage.OutputAudioSeconds, 3)));
        Assert.InRange(usage.MeteredAudioSeconds, 0.0, 0.16 + 1e-9);
    }

    // The pipeline reports after the handler returned, which can be after the client saw the close.
    private async Task<SharplightUsage> UsageAsync()
    {
        static bool Live(SharplightUsage usage) => usage.Api == SharplightApiNames.AudioConversation && usage.Streaming;
        for (int i = 0; i < 500; i++)
        {
            if (_usage.Usages.Where(Live).ToList() is [var usage])
            {
                return usage;
            }

            await Task.Delay(10, Ct);
        }

        return Assert.Single(_usage.Usages, Live);
    }

    private sealed class Admission(ILiveAudioBudget budget) : IRequestAdmission
    {
        public ValueTask<IAsyncDisposable?> AdmitAsync(SharplightRequestContext context, string model, HttpContext http, CancellationToken cancellationToken)
        {
            http.SetSharplightAudioBudget(budget);
            return ValueTask.FromResult<IAsyncDisposable?>(null);
        }
    }

    private sealed class Budget(TimeSpan limit) : ILiveAudioBudget
    {
        public TimeSpan Consumed { get; private set; }

        public bool TryConsume(TimeSpan audio)
        {
            Consumed += audio;
            return Consumed < limit;
        }
    }
}
