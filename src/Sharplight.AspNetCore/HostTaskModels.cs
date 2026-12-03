using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Hosting;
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

    private static async Task<(T Client, IDisposable Lease)?> TryAcquireCoreAsync<T>(HttpContext http, string? requested, string what, Func<ITaskClientModel, T?> find, bool admit = true)
        where T : class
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

        if (!ctx.Host.Contains(target) || !ctx.IsServed(target) || ctx.Host.Get(target)?.Kind != HostedModelKind.TaskModel)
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
