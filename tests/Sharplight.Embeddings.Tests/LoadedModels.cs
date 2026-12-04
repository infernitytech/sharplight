using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// The models the test classes reuse across their cases, a few per device: loading the same model for every theory row costs time, but
/// keeping every model of the suite loaded does not fit. Under Vulkan the classes' unbounded caches held every model of the run (device
/// buffers plus host copies) until the process climbed to 49 GB RSS and was OOM-killed, and later cases found the 24 GB GPU full (#1285).
/// The least recently used model of a device is disposed (client first) when a new one is loaded beyond <see cref="PerDevice"/>.
/// The suite runs its tests one at a time (CollectionPerAssembly), so a model is never evicted while another test uses it; a test may
/// hold up to <see cref="PerDevice"/> cached models of one device at once.
/// </summary>
internal static class LoadedModels
{
    /// <summary>Models kept loaded per device.</summary>
    public const int PerDevice = 2;

    // Most recently used first.
    private static readonly LinkedList<(string Key, DeviceSlot Device, TaskModel Model, ITaskClient Client, string? Package)> s_entries = new();

    /// <summary>
    /// The cached client under <paramref name="key"/> on <paramref name="device"/>, else the one <paramref name="load"/> creates (the cache
    /// owns and disposes the pair). The key names everything that makes the load different (model, format, client type, options).
    /// <paramref name="package"/>: a package file the load converts into the temp folder; it is deleted with the model (converted
    /// packages of a whole run filled the temp folder, #1049 / #1285) and converted again when the model is loaded again.
    /// </summary>
    public static (TaskModel Model, T Client) Get<T>(string key, DeviceSlot device, Func<(TaskModel Model, T Client)> load, string? package = null)
        where T : class, ITaskClient
    {
        lock (s_entries)
        {
            for (var node = s_entries.First; node is not null; node = node.Next)
            {
                if (node.Value.Key == key && ReferenceEquals(node.Value.Device, device))
                {
                    s_entries.Remove(node);
                    s_entries.AddFirst(node);
                    return (node.Value.Model, (T)node.Value.Client);
                }
            }

            // Release before loading: the new model needs the room.
            var onDevice = s_entries.Where(e => ReferenceEquals(e.Device, device)).ToList();
            for (int i = onDevice.Count - 1; i >= PerDevice - 1; i--)
            {
                s_entries.Remove(onDevice[i]);
                Release(onDevice[i]);
            }

            var (model, client) = load();
            s_entries.AddFirst((key, device, model, client, package));
            return (model, client);
        }
    }

    private static void Release((string Key, DeviceSlot Device, TaskModel Model, ITaskClient Client, string? Package) entry)
    {
        entry.Client.Dispose();
        entry.Model.Dispose();
        if (entry.Package is { } package && !s_entries.Any(e => e.Package == package))
        {
            // Another device's entry may still read the same package.
            File.Delete(package);
        }
    }
}
