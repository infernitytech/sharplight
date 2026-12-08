using Sharplight.Runtime;

namespace Sharplight.Tasks;

/// <summary>Helpers on the compiled graphs a generator keeps by name.</summary>
internal static class CompiledModels
{
    /// <summary>Removes the graph stored under <paramref name="key"/> and disposes it; does nothing when there is none.</summary>
    /// <param name="compiled">The generator's compiled graphs.</param>
    /// <param name="key">The name of the graph to release.</param>
    public static void Release(Dictionary<string, CompiledModel> compiled, string key)
    {
        if (compiled.Remove(key, out var model))
        {
            model.Dispose();
        }
    }
}
