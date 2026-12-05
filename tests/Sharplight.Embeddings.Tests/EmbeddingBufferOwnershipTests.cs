using Microsoft.Extensions.DependencyInjection;
using Sharplight.Tasks;
using Sharplight.Tests;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// Buffer ownership of text embeddings (#1515, docs/api/buffers.md): <see cref="TextEmbeddingResult"/> owns one block rented from the model's
/// <see cref="TaskLoadOptions.BufferPool"/> and returns it on dispose, <see cref="ITextEmbedder.EmbedIntoAsync"/> writes into the caller's memory
/// and keeps nothing rented, and a batch embed allocates no per-vector arrays. Runs on the CPU with ettin-encoder-32m (ModernBERT, mean pooling);
/// a small <see cref="TaskLoadOptions.MaxBatchTokens"/> splits the batch into several forward passes.
/// </summary>
public sealed class EmbeddingBufferOwnershipTests
{
    private static readonly string[] Texts =
    [
        "Paris is the capital and largest city of France.",
        "Berlin is the capital of Germany.",
        "The quick brown fox jumps over the lazy dog.",
        "Vectors go into the database without a copy.",
        "What is the capital of France?",
        "Embeddings are views of one pooled block.",
    ];

    private static (TaskModel Model, TextEmbedderClient Client) Load(BufferPool pool)
    {
        string path = Env.Hf("ettin-encoder-32m");
        Env.RequireModel(path);
        var options = new TaskLoadOptions { ModelPath = path, Devices = [Env.Device("cpu")], BufferPool = pool };
        EncoderLoadDefaults.Apply(options);
        options.MaxBatchTokens = 32;
        var model = TaskModel.Load(TestHost.Loader, options);
        try
        {
            return (model, (TextEmbedderClient)TestHost.Services.GetRequiredService<TaskClientProvider>().Create<ITextEmbedder>(model));
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>The result's block comes from the model's pool and goes back on dispose; its rows match the per-sequence arrays of the old path.</summary>
    [Fact]
    public async Task Results_go_back_to_the_pool_on_dispose()
    {
        var pool = new CountingBufferPool();
        var (model, client) = Load(pool);
        using var owned = model;
        using var c = client;
        var ct = TestContext.Current.CancellationToken;

        var result = await client.EmbedAsync(Texts, null, ct);
        Assert.Equal(1, pool.Outstanding);
        Assert.Equal(Texts.Length, result.Embeddings.Count);
        var legacy = client.Runner.Run([.. Texts.Select(t => new PackedSequence(client.Tokenize(t)))]);
        for (int i = 0; i < Texts.Length; i++)
        {
            Assert.Equal(client.Dimensions, result.Embeddings[i].Length);
            Assert.Equal(legacy[i], result.Embeddings[i].ToArray());
        }

        result.Dispose();
        result.Dispose();
        Assert.Equal(0, pool.Outstanding);
        Assert.True(result.IsDisposed);
        Assert.Throws<ObjectDisposedException>(() => result.Embeddings[0]);

        // A Dimensions cut runs through a scratch block from the same pool; both go back.
        int dims = client.Dimensions / 2;
        using (var cut = await client.EmbedAsync(Texts, new TextEmbeddingOptions { Dimensions = dims }, ct))
        {
            Assert.Equal(1, pool.Outstanding);
            Assert.All(cut.Embeddings, row => Assert.Equal(dims, row.Length));
        }

        Assert.Equal(0, pool.Outstanding);
    }

    /// <summary><see cref="ITextEmbedder.EmbedIntoAsync"/> fills the caller's buffer with the vectors <see cref="ITextEmbedder.EmbedAsync"/> returns and keeps nothing rented.</summary>
    [Fact]
    public async Task Embed_into_a_caller_buffer()
    {
        var pool = new CountingBufferPool();
        var (model, client) = Load(pool);
        using var owned = model;
        using var c = client;
        var ct = TestContext.Current.CancellationToken;

        foreach (int? dims in new int?[] { null, client.Dimensions / 4 })
        {
            var options = new TextEmbeddingOptions { Dimensions = dims };
            int d = dims ?? client.Dimensions;
            var block = new float[Texts.Length * d];
            var counts = await client.EmbedIntoAsync(Texts, block, options, ct);
            Assert.Equal(0, pool.Outstanding);
            using var result = await client.EmbedAsync(Texts, options, ct);
            Assert.Equal(result.TokenCounts, counts);
            for (int i = 0; i < Texts.Length; i++)
            {
                Assert.Equal(result.Embeddings[i].ToArray(), block.AsSpan(i * d, d).ToArray());
            }

            await Assert.ThrowsAsync<ArgumentException>(() => client.EmbedIntoAsync(Texts, new float[block.Length - 1], options, ct));
        }
    }

    /// <summary>
    /// Allocation of a batch embed on the calling thread (<see cref="TextEmbedderClient.Embed"/>, the body of <see cref="ITextEmbedder.EmbedAsync"/>),
    /// with the shared pool: beyond what the forward passes allocate themselves (measured by running into a preallocated buffer) and the
    /// tokenization, the pooled path allocates only bookkeeping (lengths, token counts, the result object), where the old path allocated
    /// one array per vector plus one per forward pass. The passes themselves allocate almost nothing either (#1525).
    /// </summary>
    [Fact]
    public void Batch_embed_allocates_no_vectors()
    {
        var (model, client) = Load(BufferPool.Shared);
        using var owned = model;
        using var c = client;
        string[] texts = [.. Enumerable.Range(0, 64).Select(i => Texts[i % Texts.Length])];
        var seqs = texts.Select(t => new PackedSequence(client.Tokenize(t))).ToArray();
        var floor = new float[client.Runner.OutputLength(seqs)];
        for (int i = 0; i < 2; i++)
        {
            client.Embed(texts).Dispose();
            _ = client.Runner.Run(seqs);
            client.Runner.Run(seqs, floor);
        }

        long before = GC.GetAllocatedBytesForCurrentThread();
        client.Runner.Run(seqs, floor);
        long engine = GC.GetAllocatedBytesForCurrentThread() - before;

        before = GC.GetAllocatedBytesForCurrentThread();
        _ = texts.Select(t => client.Tokenize(t)).ToArray();
        long tokenize = GC.GetAllocatedBytesForCurrentThread() - before;

        before = GC.GetAllocatedBytesForCurrentThread();
        client.Embed(texts).Dispose();
        long pooled = GC.GetAllocatedBytesForCurrentThread() - before;

        // The old path: per-sequence arrays from the runner, then one ReadOnlyMemory per vector.
        before = GC.GetAllocatedBytesForCurrentThread();
        var legacy = client.Runner.Run(seqs);
        _ = legacy.Select(v => new ReadOnlyMemory<float>(v)).ToArray();
        long arrays = GC.GetAllocatedBytesForCurrentThread() - before;

        long vectors = (long)texts.Length * client.Dimensions * sizeof(float);
        long pooledOwn = pooled - engine - tokenize;
        long legacyOwn = arrays - engine;
        TestContext.Current.TestOutputHelper?.WriteLine(
            $"batch of {texts.Length} x {client.Dimensions} (vectors {vectors:N0} B): forward passes {engine:N0} B, tokenization {tokenize:N0} B; "
            + $"result path pooled {pooledOwn:N0} B vs old arrays {legacyOwn:N0} B");
        // The engine floor (#1525): a warm pass on the CPU provider allocates (almost) nothing; 7,117,416 B per call before (one thread job
        // with its counter array per parallel loop, shape arrays per output read, closures in symbol evaluation, LINQ in CompiledModel).
        Assert.True(engine < 16 * 1024, $"the forward passes allocated {engine:N0} B on the calling thread");
        Assert.True(legacyOwn >= vectors, $"the old path allocated {legacyOwn:N0} B beyond the passes, less than the vectors' {vectors:N0} B");
        Assert.True(pooledOwn < vectors / 8, $"the pooled path allocated {pooledOwn:N0} B beyond the passes and tokenization (vectors {vectors:N0} B)");
    }
}
