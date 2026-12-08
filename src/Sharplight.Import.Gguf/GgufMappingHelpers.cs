namespace Sharplight.Import.Gguf;

/// <summary>Hyper-parameter conventions shared by several mappings.</summary>
internal static class GgufMappingHelpers
{
    /// <summary>Default RoPE base frequency when the file does not store one.</summary>
    public const float DefaultRopeBase = 10000f;

    /// <summary>
    /// Canonical pooling of llama.cpp's <c>pooling_type</c> (0 none, 1 mean, 2 cls, 3 last, 4 rank, which reads the cls row); null when the
    /// file has no (or an unknown) pooling type.
    /// </summary>
    public static string? Pooling(GgufMetadataView g) => g.Int("pooling_type", -1) switch
    {
        0 => "none",
        1 => "mean",
        2 or 4 => "cls",
        3 => "last",
        _ => null,
    };

    /// <summary>
    /// The canonical (exclusive) bound of llama.cpp's symmetric sliding window: <c>n_swa</c> keys around the query, i.e. at most
    /// <c>n_swa / 2</c> positions away.
    /// </summary>
    public static int SymmetricWindow(int slidingWindow) => slidingWindow / 2 + 1;

    /// <summary>Adds <c>{prefix}context_length</c> when the file states a training context.</summary>
    public static void AddContextLength(Dictionary<string, object> md, string prefix, GgufMetadataView g)
    {
        if (g.Has("context_length"))
        {
            md[prefix + "context_length"] = g.Int("context_length");
        }
    }

    /// <summary>
    /// Layer flags (1 = sliding window) for the llama.cpp convention "every <paramref name="pattern"/>-th layer is global":
    /// layer <c>il</c> slides when <c>il % pattern &lt; pattern - 1</c>.
    /// </summary>
    public static int[] SlidingLayers(int layerCount, int pattern)
        => Enumerable.Range(0, layerCount).Select(il => il % pattern < pattern - 1 ? 1 : 0).ToArray();

    /// <summary>
    /// Sliding-window layer flags as llama.cpp's <c>load_swa_pattern</c> derives them: the per-layer array
    /// <c>attention.sliding_window_pattern</c> when the file stores one, otherwise the period from that key (default
    /// <paramref name="defaultPattern"/>) with the global layer last in each period, or first when <paramref name="denseFirst"/>.
    /// </summary>
    public static int[] SlidingLayers(GgufMetadataView g, int layerCount, int defaultPattern, bool denseFirst)
    {
        if (g.Raw("attention.sliding_window_pattern") is Array flags)
        {
            return flags.Cast<object>().Take(layerCount).Select(flag => Convert.ToBoolean(flag) ? 1 : 0).ToArray();
        }

        int pattern = g.Int("attention.sliding_window_pattern", defaultPattern);
        if (!denseFirst)
        {
            return pattern == 0 ? Enumerable.Repeat(1, layerCount).ToArray() : SlidingLayers(layerCount, pattern);
        }

        return Enumerable.Range(0, layerCount).Select(il => pattern == 0 || il % pattern != 0 ? 1 : 0).ToArray();
    }

    /// <summary>
    /// An integer key that llama.cpp reads with <c>get_key_or_arr</c>: the per-layer array when the file stores one (the first
    /// <paramref name="layerCount"/> entries), otherwise the scalar repeated; <paramref name="fallback"/> repeated when the key is absent.
    /// </summary>
    public static int[] PerLayer(GgufMetadataView g, string key, int layerCount, int? fallback = null)
    {
        if (g.Raw(key) is Array values)
        {
            return values.Cast<object>().Take(layerCount).Select(Convert.ToInt32).ToArray();
        }

        return Enumerable.Repeat(fallback is { } value ? g.Int(key, value) : g.Int(key), layerCount).ToArray();
    }

    /// <summary>A float key that llama.cpp reads with <c>get_key_or_arr</c>: the per-layer array, or the scalar repeated (zeros when absent).</summary>
    public static float[] PerLayerFloat(GgufMetadataView g, string key, int layerCount)
    {
        if (g.Raw(key) is Array values)
        {
            return values.Cast<object>().Take(layerCount).Select(Convert.ToSingle).ToArray();
        }

        return Enumerable.Repeat(g.Float(key, 0f), layerCount).ToArray();
    }

    /// <summary>
    /// The canonical name of a tensor of a mapping whose names are either global (looked up whole) or <c>blk.{n}.{suffix}</c> block tensors
    /// (<c>layers.{n}.{canonical suffix}</c>); null when the tensor is in neither table.
    /// </summary>
    /// <param name="name">The GGUF tensor name.</param>
    /// <param name="globalNames">The canonical names of the tensors outside the blocks, by GGUF name.</param>
    /// <param name="layerNames">The canonical names of the block tensors, by GGUF suffix.</param>
    public static string? MapBlockWeightName(string name, IReadOnlyDictionary<string, string> globalNames, IReadOnlyDictionary<string, string> layerNames)
    {
        if (globalNames.TryGetValue(name, out var globalName))
        {
            return globalName;
        }

        var m = GgufTensorNames.Block().Match(name);
        return m.Success && layerNames.TryGetValue(m.Groups[2].Value, out var c) ? $"layers.{m.Groups[1].Value}.{c}" : null;
    }
}
