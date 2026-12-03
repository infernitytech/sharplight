using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Paged KV caches (<see cref="MultiSequence.Transform(ComputeGraph, int, int, int)"/> with a block size): CacheWrite and
/// CachedAttention of several sequences whose positions live in shuffled, non-contiguous blocks of one pool, Vulkan against the
/// CPU oracle. The steps mix prefill chunks of several tiles (flash kernels), short chunks and single decode rows (split-K),
/// and a slot that starts over in blocks another slot released.
/// </summary>
public sealed class PagedAttentionTests
{
    private const int BlockSize = 16;
    private const int ThreeSlots = 3;
    private const int ThreeSlotContext = 256;
    private const int ThreeSlotPoolBlocks = 40;   // < slots * context / BlockSize: the slots share the pool

    [Theory]
    [InlineData("f16", 64, 64, 8, 2)]
    [InlineData("f16", 64, 64, 16, 2)]   // 8 heads per KV head: the tensor-core decode kernel on CUDA
    [InlineData("f16", 128, 128, 16, 4)]
    [InlineData("f16", 256, 256, 24, 4)]   // head sizes 256 / 512: the wide form of the tensor-core decode kernel on CUDA
    [InlineData("f16", 512, 512, 32, 4)]
    [InlineData("q8_0", 64, 64, 8, 2)]
    [InlineData("f8e4m3_b32", 64, 64, 8, 2)]
    [InlineData("f8e4m3_b32", 128, 128, 16, 4)]   // FP8 rows on CUDA's tensor-core decode kernel (ND_KVF8)
    [InlineData("f8e4m3_b32", 128, 128, 32, 8)]
    [InlineData("f32", 64, 64, 4, 4)]
    [InlineData("f16", 576, 512, 16, 1)]   // latent attention (fa_mqa)
    [InlineData("q4_0", 288, 256, 40, 1)]
    [InlineData("f16", 12, 12, 4, 2)]   // head size not a multiple of 8
    public void PagedAttentionMatchesCpu(string cacheType, int D, int valueDims, int Hq, int Hkv)
    {
        var script = new List<(int Slot, int Tokens)[]>
        {
            new[] { (0, 70), (1, 5) },
            new[] { (0, 1), (1, 1), (2, 40) },
            new[] { (0, 1), (1, 1), (2, 1) },
            new[] { (0, 2), (1, 130), (2, 1) },
            new[] { (0, 33), (2, 1) },   // slot 0: new sequence
            new[] { (0, 1), (1, 1), (2, 1) },
        };
        Check(cacheType, D, valueDims, Hq, Hkv, ThreeSlots, ThreeSlotContext, ThreeSlotPoolBlocks, script, resetStep: 4, maxTokens: 192);
    }

    /// <summary>
    /// The script above at head size 512 (Gemma 4's global layers) over 16-row blocks (the serving default: each 32-key tile of the Vulkan
    /// flash attention on workgroup-scope cooperative matrices, attention.slang <c>fc2</c>, spans two pages) and 64-row blocks (tiles inside
    /// one page).
    /// </summary>
    [Theory]
    [InlineData("f16", 16)]
    [InlineData("q8_0", 16)]
    [InlineData("f16", 64)]
    [InlineData("q8_0", 64)]
    public void PagedWideHeads(string cacheType, int blockSize)
    {
        var script = new List<(int Slot, int Tokens)[]>
        {
            new[] { (0, 70), (1, 5) },
            new[] { (0, 1), (1, 1), (2, 40) },
            new[] { (0, 2), (1, 130), (2, 1) },
            new[] { (0, 33), (2, 1) },   // slot 0: new sequence
            new[] { (0, 1), (1, 1), (2, 1) },
        };
        Check(cacheType, 512, 512, 16, 2, ThreeSlots, ThreeSlotContext, 640 / blockSize, script, resetStep: 3, maxTokens: 192, blockSize: blockSize);
    }

    /// <summary>
    /// Prompt steps of a single run in a shared paged pool (#910): on Metal with tensor operations `fm` converts the run's rows of a quantized
    /// cache into an f16 copy by key position first (attention.slang <c>fm_kv16</c>) and reads that from device memory; steps of several runs
    /// keep the staged tiles. A second sequence's prompt after the first's, one continuing over earlier blocks, and a window.
    /// </summary>
    [Theory]
    [InlineData("q8_0", 128, 128, 16, 4, 0)]
    [InlineData("q8_0", 256, 256, 8, 2, 40)]
    [InlineData("q8_0", 512, 512, 16, 2, 0)]
    [InlineData("q4_0", 288, 256, 8, 1, 0)]
    [InlineData("f8e4m3_b32", 64, 64, 8, 2, 17)]
    [InlineData("f8e4m3_b32", 256, 256, 8, 2, 40)]   // Gemma 4 E4B's window / global layers over FP8 rows: fe (#1325)
    [InlineData("f8e4m3_b32", 512, 512, 16, 2, 0)]
    public void PagedSingleRunPrompts(string cacheType, int D, int valueDims, int Hq, int Hkv, int window)
    {
        var script = new List<(int Slot, int Tokens)[]>
        {
            new[] { (0, 70) },
            new[] { (1, 100) },
            new[] { (0, 1), (1, 1) },
            new[] { (0, 66) },
            new[] { (2, 40) },
            new[] { (0, 1), (1, 1), (2, 1) },
        };
        Check(cacheType, D, valueDims, Hq, Hkv, ThreeSlots, ThreeSlotContext, ThreeSlotPoolBlocks, script, resetStep: -1, maxTokens: 192, window: window);
    }

    /// <summary>
    /// More sequences than the decode kernel's rows (64 on CUDA): short prompts of all of them (the mixed form, every run short), a
    /// decode row each (no run long enough for flash attention: its launch runs no blocks), decode rows next to one prompt chunk of 40
    /// rows (both halves of the mixed form), then decode rows again.
    /// </summary>
    [Theory]
    [InlineData("f16", 128, 128, 16, 4)]
    [InlineData("f16", 64, 64, 8, 2)]
    [InlineData("f16", 256, 256, 8, 2)]
    [InlineData("q8_0", 64, 64, 8, 2)]
    [InlineData("f8e4m3_b32", 128, 128, 32, 8)]
    [InlineData("f8e4m3_b32", 64, 64, 8, 2)]
    public void ManySequencesDecodeOneRowEach(string cacheType, int D, int valueDims, int Hq, int Hkv)
    {
        const int slots = 72;
        var prompts = Enumerable.Range(0, slots).Select(s => (s, 3 + s % 5)).ToArray();
        var decode = Enumerable.Range(0, slots).Select(s => (s, 1)).ToArray();
        var mixed = Enumerable.Range(0, slots).Select(s => (s, s == slots - 1 ? 40 : 1)).ToArray();
        var script = new List<(int Slot, int Tokens)[]> { prompts, decode, mixed, decode };
        Check(cacheType, D, valueDims, Hq, Hkv, slots, 64, slots * 4, script, resetStep: -1, maxTokens: 512);
    }

    /// <summary>
    /// Decode rows of 64 sequences of 520-620 keys at head size 64 with 8 workgroups per row (Llama-3.2-1B's 32 / 8 heads): on CUDA the
    /// hand-written decode kernel runs one key range per row there (at least two blocks per SM, <c>DEC_ONE_RANGE_WG</c>, #713) where its
    /// split rule alone gives two ranges and the combine; also the rows of 8 sequences (several ranges).
    /// </summary>
    [Theory]
    [InlineData("f16")]
    [InlineData("f8e4m3_b32")]
    public void ManySequencesLongContextsDecode(string cacheType)
    {
        const int slots = 64;
        var prompt = Enumerable.Range(0, slots).Select(s => (s, 170 + s % 7 * 15)).ToArray();
        var decode = Enumerable.Range(0, slots).Select(s => (s, 1)).ToArray();
        var few = Enumerable.Range(0, 8).Select(s => (s * 8, 1)).ToArray();
        var script = new List<(int Slot, int Tokens)[]> { prompt, prompt, prompt, decode, few, decode };
        Check(cacheType, 64, 64, 32, 8, slots, 1024, slots * 1024 / BlockSize, script, resetStep: -1, maxTokens: slots * 260);
    }

    private static void Check(string cacheType, int D, int valueDims, int Hq, int Hkv, int slots, int slotContext, int poolBlocks,
        List<(int Slot, int Tokens)[]> script, int resetStep, int maxTokens, int blockSize = BlockSize, int window = 0)
    {
        Gpu.Require();
        bool latent = valueDims != D;
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var type = DataType.Get(cacheType);
        var kc = tg.State("kc", type, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki);
        tg.B.RuntimeScalar("n_past");
        var attrs = new List<(string, object)> { ("scale", 1f / MathF.Sqrt(D)), ("offset", "n_past") };
        if (window > 0)
        {
            attrs.Add(("window", (long)window));
        }

        Value vc = kc;
        if (latent)
        {
            attrs.Add(("v_dims", (long)valueDims));
        }
        else
        {
            var vi = tg.InF("v", T, Hkv, D);
            vc = tg.State("vc", type, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
            tg.B.CacheWrite(vc, vi);
        }

        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, vc], Attributes.From([.. attrs])));
        var g = MultiSequence.Transform(tg.B.Build(), slots, blockSize, slotContext / blockSize).Graph;
        Value In(string name) => g.Inputs.Single(v => v.Name == name);

        // Blocks are handed out from a shuffled free list; slot 0 starts over at resetStep (its blocks return to the list).
        var free = new Stack<int>(Enumerable.Range(0, poolBlocks).OrderBy(b => (b * 17) % poolBlocks));
        var owned = Enumerable.Range(0, slots).Select(_ => new List<int>()).ToArray();
        var length = new int[slots];
        var steps = new List<Step>();
        int seed = 10;
        foreach (var (step, si) in script.Select((x, i) => (x, i)))
        {
            if (si == resetStep)
            {
                owned[0].ForEach(free.Push);
                owned[0].Clear();
                length[0] = 0;
            }

            int rows = step.Sum(x => x.Tokens);
            var seqRows = new int[rows * 4];
            var runs = new int[step.Length * 4];
            int r = 0;
            for (int u = 0; u < step.Length; u++)
            {
                var (slot, n) = step[u];
                while (owned[slot].Count * blockSize < length[slot] + n)
                {
                    owned[slot].Add(free.Pop());
                }

                for (int i = 0; i < n; i++, r++)
                {
                    seqRows[r * 4] = slot;
                    seqRows[r * 4 + 1] = length[slot] + i;
                    seqRows[r * 4 + 2] = n;
                    seqRows[r * 4 + 3] = u;
                }

                runs[u * 4] = slot;
                runs[u * 4 + 1] = r - n;
                runs[u * 4 + 2] = n;
                runs[u * 4 + 3] = length[slot];
                length[slot] += n;
            }

            var table = new int[slots * (slotContext / blockSize)];
            Array.Fill(table, -1);
            for (int s = 0; s < slots; s++)
            {
                for (int j = 0; j < owned[s].Count; j++)
                {
                    table[s * (slotContext / blockSize) + j] = owned[s][j];
                }
            }

            var inputs = new List<(Value, Array)>
            {
                (In("q"), Rnd.F((long)rows * Hq * D, seed++, 4f)),
                (In("k"), Rnd.F((long)rows * Hkv * D, seed++)),
                (In(MultiSequence.RowsInput), seqRows),
                (In("sequence_runs"), runs),
                (In(MultiSequence.BlockTableInput), table),
            };
            if (!latent)
            {
                inputs.Add((In("v"), Rnd.F((long)rows * Hkv * D, seed++)));
            }

            steps.Add(new Step(rows, 0, [.. inputs]) { Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = step.Length } });
        }

        var (atol, rtol) = cacheType switch { "q8_0" => (5e-3, 1e-2), "f8e4m3_b32" => (1e-2, 2e-2), "q4_0" => (3e-2, 5e-2), _ => (2e-3, 5e-3) };
        Diff.Check("CachedAttention.paged", g, steps, atol: atol, rtol: rtol, maxTokens: maxTokens, ctx: poolBlocks * blockSize,
            what: $"{cacheType} D={D} v_dims={valueDims} Hq={Hq} Hkv={Hkv}");
    }
}
