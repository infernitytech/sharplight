using Sharplight.Tasks;

namespace Sharplight.Hosting.Loaders;

/// <summary>A loaded model of kind <c>Task</c>: what a lease on it gives access to.</summary>
public interface ITaskClientModel
{
    /// <summary>The client of type <typeparamref name="TClient"/>, or <see langword="null"/> when the model has none; valid while the lease is held.</summary>
    public TClient? FindClient<TClient>()
        where TClient : class, ITaskClient;

    /// <summary>
    /// Every client of type <typeparamref name="TClient"/>, in a fixed order: several when the model runs several requests of a one-request-at-a-time client at once
    /// (a speech-to-speech model with <see cref="HostedModelSettings.ConversationSlots"/> conversations); valid while the lease is held.
    /// </summary>
    public IReadOnlyList<TClient> FindClients<TClient>()
        where TClient : class, ITaskClient
        => FindClient<TClient>() is { } client ? [client] : [];
}
