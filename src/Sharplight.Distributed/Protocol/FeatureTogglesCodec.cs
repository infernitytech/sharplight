using System.Collections.Frozen;
using Sharplight.Runtime;

namespace Sharplight.Distributed.Protocol;

/// <summary>The feature toggles a coordinator sends to its workers: those it set from code, without the ones that describe one machine.</summary>
internal static class FeatureTogglesCodec
{
    /// <summary>
    /// Toggles that never cross machines: files and folders, devices and transports, threads and instruction sets, memory limits and the
    /// process's own role. Workers ignore them too, so no coordinator can make a worker write files.
    /// </summary>
    private static readonly FrozenSet<string> s_machineLocal = new[]
    {
        "SHARPLIGHT_CUDA_DUMP_SOURCE",
        "SHARPLIGHT_DUMP_KERNELS",
        "SHARPLIGHT_EXPERT_TRACE",
        "SHARPLIGHT_MTL_DUMP_SOURCE",
        "SHARPLIGHT_COMPILATION_CACHE",
        "SHARPLIGHT_CPU_ISA",
        "SHARPLIGHT_CPU_THREADS",
        "SHARPLIGHT_DEVICE_RESERVE_MIB",
        "SHARPLIGHT_EXPERT_HOST_RESERVE_MIB",
        "SHARPLIGHT_LIMIT_DEVICE_MEMORY",
        "SHARPLIGHT_LIMIT_HOST_VISIBLE_DEVICE_MEMORY",
        "SHARPLIGHT_LIMIT_MAX_ALLOCATION",
        "SHARPLIGHT_LIMIT_PINNED_HOST_MEMORY",
        "SHARPLIGHT_RDMA_DEVICE",
        "SHARPLIGHT_REMOTE_BOUNDARY",
        "SHARPLIGHT_REMOTE_FORWARDING",
        "SHARPLIGHT_SEGMENT_RESERVE_MIB",
        "SHARPLIGHT_SEGMENT_TRANSPORT",
        "SHARPLIGHT_VK_DEVICES",
        "SHARPLIGHT_VULKAN_LIBRARY",
        "SHARPLIGHT_WORKER_CONCURRENT_SEGMENTS",
    }.ToFrozenSet(StringComparer.Ordinal);

    /// <summary>The toggles of <paramref name="toggles"/> that apply on every machine (canonical names).</summary>
    public static Dictionary<string, string> Shared(IEnumerable<KeyValuePair<string, string>> toggles)
    {
        var shared = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var (name, value) in toggles)
        {
            string key = FeatureToggles.Normalize(name);
            if (!s_machineLocal.Contains(key))
            {
                shared[key] = value;
            }
        }

        return shared;
    }

    public static void Write(PayloadWriter w, IReadOnlyDictionary<string, string> toggles)
    {
        w.Int32(toggles.Count);
        foreach (var (name, value) in toggles.OrderBy(t => t.Key, StringComparer.Ordinal))
        {
            w.String(name).String(value);
        }
    }

    /// <summary>The toggles as sent, without machine-local ones.</summary>
    /// <exception cref="InvalidDataException">The message is corrupt or names no toggle.</exception>
    public static Dictionary<string, string> Read(PayloadReader r)
    {
        int count = r.Count();
        var toggles = new List<KeyValuePair<string, string>>();
        for (int i = 0; i < count; i++)
        {
            string name = r.String();
            if (!FeatureToggles.IsValidName(name))
            {
                throw new InvalidDataException($"Corrupt segment message (feature toggle '{name}').");
            }

            toggles.Add(new KeyValuePair<string, string>(name, r.String()));
        }

        return Shared(toggles);
    }
}
