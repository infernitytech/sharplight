using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A task-layer model for a <see cref="ModelHost"/> holding the given clients, without device memory.</summary>
internal sealed class HostedTaskModel(params ITaskClient[] clients) : LoadedModel, ITaskClientModel
{
    public override HostedModelKind Kind => HostedModelKind.TaskModel;

    public TClient? FindClient<TClient>()
        where TClient : class, ITaskClient
        => clients.OfType<TClient>().FirstOrDefault();

    public override void Dispose()
    {
    }

    /// <summary>Registers a model on <paramref name="host"/> that loads <paramref name="create"/> on first use.</summary>
    public static void Register(ModelHost host, string name, HostedModelKind kind, Func<LoadedModel> create)
        => host.Register(new ModelRegistration { Name = name, Loader = new Loader(kind, create) });

    private sealed class Loader(HostedModelKind kind, Func<LoadedModel> create) : IHostedModelLoader
    {
        public HostedModelKind Kind => kind;

        public IPreparedModel Prepare(CancellationToken cancellationToken) => new Prepared(create);
    }

    private sealed class Prepared(Func<LoadedModel> create) : IPreparedModel
    {
        public IReadOnlyList<MemoryRequirement> Requirements => [];

        public bool CanOffload => false;

        public LoadedModel Load(long? primaryLimit, CancellationToken cancellationToken = default) => create();

        public void Dispose()
        {
        }
    }
}
