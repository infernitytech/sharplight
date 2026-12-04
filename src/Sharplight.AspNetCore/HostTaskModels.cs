using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.AspNetCore;

/// <summary>Looks up the task clients of the server's <see cref="ModelHost"/> for the media endpoints (<see cref="SharplightServerOptions.ServeHostModels"/>).</summary>
internal static class HostTaskModels
{
    /// <summary>True when the endpoints serve the host's models (decided per request, so models loaded later count).</summary>
    public static bool Enabled(IServiceProvider services) => services.GetService<SharplightServerContext>()?.Options.ServeHostModels ?? false;

    /// <summary>
    /// Leases the host's task model <paramref name="requested"/> and returns its <typeparamref name="TClient"/>; <see langword="null"/> when the
    /// host does not serve such a name (the caller falls back to registered models). When the request's context has aliases
    /// (<see cref="SharplightRequestContext.Models"/>), <paramref name="requested"/> is one of them and names the host model it maps to; names outside
    /// the aliases are not served. Dispose the lease after the response is written. <c>admit</c> false leases a companion model of a request admitted for another
    /// model already (<see cref="SharplightServerContext.AcquireAsync"/>).
    /// </summary>
    /// <exception cref="ApiException">The model exists but is of another kind.</exception>
    public static async Task<(TClient Client, IDisposable Lease)?> TryAcquireAsync<TClient>(HttpContext http, string? requested, string what, bool admit = true)
        where TClient : class, ITaskClient
        => await TryAcquireCoreAsync(http, requested, what, task => task.FindClient<TClient>(), admit) is { } found ? found : null;

    /// <summary>
    /// As <see cref="TryAcquireAsync{TClient}"/>, but every <typeparamref name="TClient"/> of the model (a speech-to-speech model hosted with several conversation
    /// slots has one client per slot).
    /// </summary>
    /// <exception cref="ApiException">The model exists but is of another kind.</exception>
    public static async Task<(IReadOnlyList<TClient> Clients, IDisposable Lease)?> TryAcquireAllAsync<TClient>(HttpContext http, string? requested, string what)
        where TClient : class, ITaskClient
        => await TryAcquireCoreAsync(http, requested, what, task => task.FindClients<TClient>() is { Count: > 0 } clients ? clients : null);

    /// <summary>
    /// Leases the host's task model <paramref name="requested"/> when one of its clients takes voices from recordings (<see cref="Speech.IVoiceCloner"/>: voice-cloning
    /// speech synthesizers, MiniCPM-o 4.5's token2wav codec); <see langword="null"/> when the host serves no task model of that name.
    /// </summary>
    /// <exception cref="ApiException">The model exists but takes no voices from recordings.</exception>
    public static Task<(Speech.IVoiceCloner Client, IDisposable Lease)?> TryAcquireVoiceClonerAsync(HttpContext http, string requested)
        => TryAcquireCoreAsync(http, requested, "voice-cloning", task => task.FindClients<ITaskClient>()
            .Select(c => c.GetService(typeof(Speech.IVoiceCloner)) as Speech.IVoiceCloner).FirstOrDefault(c => c is not null));

    /// <summary>
    /// Leases the host's chat model <paramref name="requested"/> when it can hold a spoken conversation (<see cref="ChatSpeechConversation.Supports"/>: audio input and
    /// a voice of its own, Qwen2.5-Omni; #1193) and returns its <see cref="ChatSpeechConversation"/>; <see langword="null"/> when the host serves no chat model of that name.
    /// </summary>
    /// <exception cref="ApiException">The chat model cannot hold a spoken conversation.</exception>
    public static async Task<(ISpeechConversation Client, IDisposable Lease)?> TryAcquireChatConversationAsync(HttpContext http, string? requested)
    {
        if (Target(http, requested, HostedModelKind.Chat) is not { } ctx)
        {
            return null;
        }

        var lease = await ctx.AcquireAsync(http, requested, HostedModelKind.Chat);
        if (lease.As<LoadedModel>() is IChatModel chat && ChatSpeechConversation.Supports(chat.Service))
        {
            var metadata = chat.Model?.Definition is { } definition ? TaskClientMetadata.For(definition) : null;
            return (ChatSpeechConversation.For(chat.Service, metadata), lease);
        }

        lease.Dispose();
        throw ApiException.ModelNotFound($"The model '{requested}' is a chat model that cannot hold a spoken conversation (it needs audio input and a voice of its own).",
            ApiErrors.IsAnthropic(http));
    }

    // The server context when the host serves a model of the kind under the requested name (an alias of the request's context, or the host name); else null.
    private static SharplightServerContext? Target(HttpContext http, string? requested, HostedModelKind kind)
    {
        var ctx = http.RequestServices.GetService<SharplightServerContext>();
        if (ctx is null || !ctx.Options.ServeHostModels || string.IsNullOrEmpty(requested))
        {
            return null;
        }

        // With per-request aliases (SharplightRequestContext.Models) the client's name is an alias of a host model; without, it is the host name.
        string target = requested;
        if (SharplightServerContext.Aliases(http, out _) is { } aliases && !aliases.TryGetValue(requested, out target!))
        {
            return null;
        }

        return ctx.Host.Contains(target) && ctx.IsServed(target) && ctx.Host.Get(target)?.Kind == kind ? ctx : null;
    }

    private static async Task<(T Client, IDisposable Lease)?> TryAcquireCoreAsync<T>(HttpContext http, string? requested, string what, Func<ITaskClientModel, T?> find, bool admit = true)
        where T : class
    {
        if (Target(http, requested, HostedModelKind.TaskModel) is not { } ctx)
        {
            return null;
        }

        var lease = await ctx.AcquireAsync(http, requested, HostedModelKind.TaskModel, admit);
        if (lease.As<LoadedModel>() is ITaskClientModel task && find(task) is { } client)
        {
            return (client, lease);
        }

        lease.Dispose();
        throw ApiException.ModelNotFound($"The model '{requested}' is not a {what} model.", ApiErrors.IsAnthropic(http));
    }
}
