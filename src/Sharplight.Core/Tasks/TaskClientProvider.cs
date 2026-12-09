namespace Sharplight.Tasks;

/// <summary>
/// Creates task clients for loaded models from the registered <see cref="ITaskClientFactory"/> services: the factory for the model's
/// kind (<see cref="TaskModel.Description"/>) that produces the requested client interface and accepts the model. When several match,
/// the last registered wins, so a host or architecture package can override a generic implementation. Registered as a singleton by
/// <c>services.AddSharplightTasks()</c>; thread-safe.
/// </summary>
public sealed class TaskClientProvider
{
    private readonly ITaskClientFactory[] _factories;

    /// <summary>Creates the provider over the registered factories.</summary>
    /// <param name="factories">The factories, in registration order.</param>
    public TaskClientProvider(IEnumerable<ITaskClientFactory> factories)
    {
        ArgumentNullException.ThrowIfNull(factories);
        _factories = [.. factories];
    }

    /// <summary>The model kinds at least one factory serves.</summary>
    public IReadOnlyCollection<string> Kinds => [.. _factories.Select(f => f.Kind).Distinct(StringComparer.Ordinal)];

    /// <summary>True when a registered factory creates a <typeparamref name="TClient"/> for <paramref name="model"/>.</summary>
    /// <typeparam name="TClient">The client interface.</typeparam>
    /// <param name="model">The loaded model.</param>
    public bool CanCreate<TClient>(TaskModel model)
        where TClient : class, ITaskClient
        => Find(typeof(TClient), model) is not null;

    /// <summary>Creates a <typeparamref name="TClient"/> for <paramref name="model"/>; the client does not own the model.</summary>
    /// <typeparam name="TClient">The client interface, e.g. <c>ISpeechRecognizer</c>.</typeparam>
    /// <param name="model">The loaded model.</param>
    /// <exception cref="NotSupportedException">No registered factory serves the model's kind and architecture with this client interface.</exception>
    public TClient Create<TClient>(TaskModel model)
        where TClient : class, ITaskClient
        => (TClient)Create(typeof(TClient), model);

    /// <summary>
    /// Creates a <typeparamref name="TClient"/> for <paramref name="model"/> as <see cref="Create{TClient}"/> does, then prepares it
    /// (<see cref="ITaskClient.PrepareAsync"/>: compiles its graphs and runs a short warm-up) unless the model's
    /// <see cref="TaskLoadOptions.WarmUp"/> is off, so its first request runs at warm speed. The client does not own the model.
    /// </summary>
    /// <typeparam name="TClient">The client interface, e.g. <c>ISpeechRecognizer</c>.</typeparam>
    /// <param name="model">The loaded model.</param>
    /// <param name="cancellationToken">Stops the preparation; the client is disposed and the call throws.</param>
    /// <exception cref="NotSupportedException">No registered factory serves the model's kind and architecture with this client interface.</exception>
    public async Task<TClient> CreateAsync<TClient>(TaskModel model, CancellationToken cancellationToken = default)
        where TClient : class, ITaskClient
    {
        var client = Create<TClient>(model);
        try
        {
            await PrepareAsync(client, model, cancellationToken).ConfigureAwait(false);
            return client;
        }
        catch
        {
            client.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Prepares <paramref name="client"/> (<see cref="ITaskClient.PrepareAsync"/>) unless <paramref name="model"/>'s
    /// <see cref="TaskLoadOptions.WarmUp"/> (or <c>SHARPLIGHT_TASK_WARMUP</c>) is off. For hosts that create clients with <see cref="Create(Type, TaskModel)"/>.
    /// </summary>
    /// <param name="client">A client created over <paramref name="model"/>.</param>
    /// <param name="model">The model the client runs.</param>
    /// <param name="cancellationToken">Stops the preparation.</param>
    public static Task PrepareAsync(ITaskClient client, TaskModel model, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(client);
        ArgumentNullException.ThrowIfNull(model);
        return model.Options.EffectiveWarmUp() ? client.PrepareAsync(cancellationToken) : Task.CompletedTask;
    }

    /// <summary>
    /// The device memory a prepared client implementing <paramref name="clientType"/> holds for <paramref name="model"/>
    /// (<see cref="ITaskClientFactory.EstimateFootprint"/> of the factory <see cref="Create(Type, TaskModel)"/> would use), or null when
    /// no factory serves the model or the factory has no estimate.
    /// </summary>
    /// <param name="clientType">The client interface, e.g. <c>typeof(IImageGenerator)</c>.</param>
    /// <param name="model">The loaded model, with or without devices.</param>
    public Runtime.ModelFootprint? EstimateFootprint(Type clientType, TaskModel model)
    {
        ArgumentNullException.ThrowIfNull(clientType);
        ArgumentNullException.ThrowIfNull(model);
        return Find(clientType, model)?.EstimateFootprint(model);
    }

    /// <summary>
    /// The device memory <paramref name="clients"/> prepared clients implementing <paramref name="clientType"/> hold for <paramref name="model"/>:
    /// the weights once, each client's state and activations, but the pool granule a client's estimate carries
    /// (<see cref="Runtime.PlacementPlanner.GranuleBytes"/>, counted once per client by <see cref="GraphFootprint"/>) once, since the pool is the
    /// device's (#2552). Null as <see cref="EstimateFootprint(Type, TaskModel)"/>.
    /// </summary>
    /// <param name="clientType">The client interface, e.g. <c>typeof(IImageGenerator)</c>.</param>
    /// <param name="model">The loaded model, with or without devices.</param>
    /// <param name="clients">The clients over the model (at least one is counted).</param>
    public Runtime.ModelFootprint? EstimateFootprint(Type clientType, TaskModel model, int clients)
        => EstimateFootprint(clientType, model) is { } one ? ForClients(one, clients) : null;

    /// <summary>
    /// <paramref name="one"/> client's footprint scaled to <paramref name="clients"/>: state and activations per client, the weights and the
    /// granule within the activations once (an estimate below the granule carries none and scales whole).
    /// </summary>
    internal static Runtime.ModelFootprint ForClients(Runtime.ModelFootprint one, int clients)
    {
        int count = Math.Max(1, clients);
        long granule = one.ActivationBytes >= Runtime.PlacementPlanner.GranuleBytes ? Runtime.PlacementPlanner.GranuleBytes : 0;
        return new Runtime.ModelFootprint(one.WeightBytes, count * one.StateBytes, count * (one.ActivationBytes - granule) + granule);
    }

    /// <summary>Creates a client implementing <paramref name="clientType"/> for <paramref name="model"/>; the client does not own the model.</summary>
    /// <param name="clientType">The client interface, e.g. <c>typeof(ISpeechRecognizer)</c>; it derives from <see cref="ITaskClient"/>.</param>
    /// <param name="model">The loaded model.</param>
    /// <returns>A client assignable to <paramref name="clientType"/>.</returns>
    /// <exception cref="NotSupportedException">No registered factory serves the model's kind and architecture with this client interface.</exception>
    public ITaskClient Create(Type clientType, TaskModel model)
    {
        ArgumentNullException.ThrowIfNull(clientType);
        ArgumentNullException.ThrowIfNull(model);
        var factory = Find(clientType, model)
            ?? throw new NotSupportedException($"No {clientType.Name} is registered for '{model.Description.Kind}' models of architecture "
                + $"'{model.Definition.Architecture}'. Register one with services.AddTaskClientFactory(...) or services.AddSharplight().");
        var client = factory.Create(model);
        if (clientType.IsInstanceOfType(client))
        {
            return client;
        }

        client.Dispose();
        throw new InvalidOperationException($"The {factory.Kind} factory for {clientType.Name} produced a {client.GetType().Name}.");
    }

    private ITaskClientFactory? Find(Type clientType, TaskModel model)
    {
        for (int i = _factories.Length - 1; i >= 0; i--)
        {
            var factory = _factories[i];
            if (factory.Kind == model.Description.Kind && clientType.IsAssignableFrom(factory.ClientType) && factory.CanCreate(model))
            {
                return factory;
            }
        }

        return null;
    }
}
