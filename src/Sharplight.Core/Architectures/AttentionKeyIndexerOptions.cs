using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// Settings of <see cref="AttentionKeyIndexer"/>, read from the <c>{arch}.attention.key_indexer.*</c> keys (Kolibri 1.1's sparse attention):
/// <c>layers</c> (int[layer_count]: 0 = dense attention, 1 = a sparse layer that selects from the pool of the latest pool layer before it,
/// 2 = a sparse layer that selects a new pool), <c>top_k</c> (keys a query selects besides its sink and latest positions), <c>sink</c> (leading
/// positions every query attends), <c>local</c> (latest positions every query attends, its own included), <c>heads</c> (the first query heads that
/// score keys, all of key head 0's group), <c>pool_size</c> and <c>block_size</c> (a pool layer keeps the best pool_size / block_size blocks of
/// block_size positions, scored by their mean key, once a query sees more than pool_size keys) and <c>nvfp4</c> (bool, default false: the sparse
/// layers attend NVFP4-rounded keys and values, and score with NVFP4-rounded queries, keys and block means).
/// </summary>
/// <param name="Layers">Per layer: 0 dense, 1 selects from the latest pool, 2 selects a new pool.</param>
/// <param name="TopK">Keys a query selects besides its sink and latest positions.</param>
/// <param name="Sink">Leading positions every query attends.</param>
/// <param name="Local">Latest positions every query attends, its own included.</param>
/// <param name="Heads">Query heads that score keys (the first ones).</param>
/// <param name="PoolSize">Positions a pool holds.</param>
/// <param name="BlockSize">Positions per pool block.</param>
/// <param name="Nvfp4">NVFP4 keys, values and scoring.</param>
internal sealed record AttentionKeyIndexerOptions(int[] Layers, int TopK, int Sink, int Local, int Heads, int PoolSize, int BlockSize, bool Nvfp4)
{
    /// <summary>Keys a query attends at most: <see cref="TopK"/> + <see cref="Sink"/> + <see cref="Local"/>.</summary>
    public int Budget => TopK + Sink + Local;

    /// <summary>Whether layer <paramref name="il"/> attends sparsely.</summary>
    public bool IsSparse(int il) => il < Layers.Length && Layers[il] > 0;

    /// <summary>Whether layer <paramref name="il"/> selects a new pool.</summary>
    public bool SelectsPool(int il) => il < Layers.Length && Layers[il] == 2;

    /// <summary>Reads the options of <paramref name="src"/>; null when the model has no key indexer.</summary>
    /// <param name="src">The model source.</param>
    /// <param name="layerCount">The decoder's layer count.</param>
    /// <exception cref="InvalidDataException">The settings are inconsistent.</exception>
    public static AttentionKeyIndexerOptions? Read(ModelSource src, int layerCount)
    {
        int[] layers = src.Arch("attention.key_indexer.layers", Array.Empty<int>());
        if (!layers.Any(kind => kind > 0))
        {
            return null;
        }

        var options = new AttentionKeyIndexerOptions(layers, src.Arch("attention.key_indexer.top_k", 0), src.Arch("attention.key_indexer.sink", 0),
            src.Arch("attention.key_indexer.local", 1), src.Arch("attention.key_indexer.heads", 0), src.Arch("attention.key_indexer.pool_size", 0),
            src.Arch("attention.key_indexer.block_size", 1), src.Arch("attention.key_indexer.nvfp4", false));
        if (layers.Length != layerCount || layers.Any(kind => kind is < 0 or > 2))
        {
            throw new InvalidDataException($"attention.key_indexer.layers needs {layerCount} entries of 0, 1 or 2.");
        }

        if (options.TopK < 1 || options.Sink < 0 || options.Local < 1 || options.Heads < 1 || options.BlockSize < 1 || options.PoolSize < options.BlockSize
            || options.PoolSize % options.BlockSize != 0)
        {
            throw new InvalidDataException("attention.key_indexer: top_k, local, heads and block_size must be positive, pool_size a multiple of block_size.");
        }

        // The latest positions cover a query's incomplete block, which the pool (complete blocks only) never lists.
        if (options.Local < options.BlockSize - 1)
        {
            throw new InvalidDataException("attention.key_indexer.local must cover an incomplete block (at least block_size - 1 positions).");
        }

        int first = Array.FindIndex(layers, kind => kind > 0);
        if (layers[first] != 2)
        {
            throw new InvalidDataException("attention.key_indexer: the first sparse layer must select a pool.");
        }

        return options;
    }
}
