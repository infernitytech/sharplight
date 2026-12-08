using Sharplight.Runtime;

namespace Sharplight.Tasks;

/// <summary>The one-time teardown of task clients that serialize their calls with a gate over compiled graphs.</summary>
internal static class ClientDisposal
{
    /// <summary>Disposes a client's compiled graph and gate once; later calls do nothing.</summary>
    /// <param name="disposed">The client's disposed flag; set here, before anything is disposed.</param>
    /// <param name="compiled">The client's compiled graph.</param>
    /// <param name="gate">The client's call gate, disposed last.</param>
    public static void Dispose(ref bool disposed, CompiledModel compiled, SemaphoreSlim gate)
        => Dispose(ref disposed, compiled, [], gate);

    /// <summary>Disposes a client's compiled graphs and gate once; later calls do nothing.</summary>
    /// <param name="disposed">The client's disposed flag; set here, before anything is disposed.</param>
    /// <param name="compiled">The client's main compiled graph, disposed first.</param>
    /// <param name="others">Further compiled graphs of the client, disposed after <paramref name="compiled"/> in order.</param>
    /// <param name="gate">The client's call gate, disposed last.</param>
    public static void Dispose(ref bool disposed, CompiledModel compiled, IEnumerable<CompiledModel> others, SemaphoreSlim gate)
    {
        if (disposed)
        {
            return;
        }

        disposed = true;
        compiled.Dispose();
        foreach (var other in others)
        {
            other.Dispose();
        }

        gate.Dispose();
    }
}
