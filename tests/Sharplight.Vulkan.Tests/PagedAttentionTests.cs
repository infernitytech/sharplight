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
    [InlineData("f8e4m3", 64, 64, 8, 2)]   // per-tensor FP8 rows (#1956): ND_KVF8 = 2 on CUDA
    [InlineData("f8e4m3", 128, 128, 16, 4)]
    [InlineData("f8e4m3", 128, 128, 32, 8)]
    [InlineData("f8e4m3*", 64, 64, 8, 2)]   // with static per-tensor k / v scales (#1975)
    [InlineData("f8e4m3*", 128, 128, 16, 4)]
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
    /// cache into an f16 copy by key position first (attention.slang <c>fm_kv16</c>) and reads that from device memory (steps of several runs:
    /// <see cref="PagedMultiRunPrompts"/>). A second sequence's prompt after the first's, one continuing over earlier blocks, and a window.
    /// </summary>
    [Theory]
    [InlineData("q8_0", 128, 128, 16, 4, 0)]
    [InlineData("q8_0", 256, 256, 8, 2, 40)]
    [InlineData("q8_0", 512, 512, 16, 2, 0)]
    [InlineData("q4_0", 288, 256, 8, 1, 0)]
    [InlineData("f16", 256, 256, 8, 2, 40)]   // f16 in 16-row blocks with a window: runs long against it take the copy (#1431)
    [InlineData("f8e4m3_b32", 64, 64, 8, 2, 17)]
    [InlineData("f8e4m3_b32", 256, 256, 8, 2, 40)]   // Gemma 4 E4B's window / global layers over FP8 rows: fe (#1325)
    [InlineData("f8e4m3_b32", 512, 512, 16, 2, 0)]
    [InlineData("f8e4m3", 64, 64, 8, 2, 17)]
    [InlineData("f8e4m3", 128, 128, 16, 4, 0)]
    [InlineData("f8e4m3", 256, 256, 8, 2, 40)]
    [InlineData("f8e4m3", 512, 512, 16, 2, 0)]
    [InlineData("f8e4m3*", 128, 128, 16, 4, 0)]   // static per-tensor k / v scales (#1975): FN_KVF8 = 2 on CUDA
    [InlineData("f8e4m3*", 256, 256, 8, 2, 40)]
    [InlineData("f8e4m3*", 512, 512, 16, 2, 0)]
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
    /// Prompt steps of several runs and mixed steps in a shared paged pool (#1218): on Metal with tensor operations `fm` converts each run's
    /// rows (quantized caches, and f16 caches in 16-row blocks, which hold no whole 32-key tile) into a region of its own of the f16 copy, found
    /// by counting the converted runs before it (attention.slang <c>fm_kv16</c>). Three prompts at once (one short), two continuing over
    /// earlier blocks, then decode rows of 72 sequences next to three prompt chunks (the mixed form, whose flash half converts only its long
    /// runs), and decode rows.
    /// </summary>
    [Theory]
    [InlineData("q8_0", 128, 16, 4, 0)]
    [InlineData("q8_0", 256, 8, 2, 40)]
    [InlineData("q8_0", 512, 16, 2, 0)]
    [InlineData("f16", 128, 16, 4, 0)]
    [InlineData("f16", 256, 8, 2, 40)]
    [InlineData("f16", 512, 16, 2, 0)]
    [InlineData("f8e4m3_b32", 256, 8, 2, 40)]
    [InlineData("f8e4m3", 128, 16, 4, 0)]
    public void PagedMultiRunPrompts(string cacheType, int D, int Hq, int Hkv, int window)
    {
        const int slots = 72, slotContext = 256;
        var mixed = Enumerable.Range(0, slots).Select(s => (s, s switch { 1 => 20, 4 => 40, 5 => 50, _ => 1 })).ToArray();
        var decode = Enumerable.Range(0, slots).Select(s => (s, 1)).ToArray();
        var script = new List<(int Slot, int Tokens)[]>
        {
            new[] { (0, 70), (1, 100), (2, 3) },
            new[] { (0, 66), (3, 40) },
            mixed,
            decode,
        };
        Check(cacheType, D, D, Hq, Hkv, slots, slotContext, slots * slotContext / BlockSize, script, resetStep: -1, maxTokens: 192, window: window);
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
    [InlineData("f8e4m3", 128, 128, 32, 8)]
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
    /// hand-written decode kernel runs one key range per row there (at least one block per SM, <c>DEC_ONE_RANGE_WG</c>, #713 / #896) where its
    /// split rule alone gives two ranges and the combine; also the rows of 8 sequences (several ranges). Head size 128 with 8 query heads per
    /// KV head (Qwen3-30B-A3B's 32 / 4: 4 blocks per row) takes the same rule from 4 heads per block (#1448).
    /// </summary>
    [Theory]
    [InlineData("f16", 64, 32, 8)]
    [InlineData("f8e4m3_b32", 64, 32, 8)]
    [InlineData("f8e4m3", 128, 32, 8)]
    [InlineData("f8e4m3*", 128, 32, 8)]
    [InlineData("f16", 128, 32, 4)]
    public void ManySequencesLongContextsDecode(string cacheType, int D, int Hq, int Hkv)
    {
        const int slots = 64;
        var prompt = Enumerable.Range(0, slots).Select(s => (s, 170 + s % 7 * 15)).ToArray();
        var decode = Enumerable.Range(0, slots).Select(s => (s, 1)).ToArray();
        var few = Enumerable.Range(0, 8).Select(s => (s * 8, 1)).ToArray();
        var script = new List<(int Slot, int Tokens)[]> { prompt, prompt, prompt, decode, few, decode };
        Check(cacheType, D, D, Hq, Hkv, slots, 1024, slots * 1024 / BlockSize, script, resetStep: -1, maxTokens: slots * 260);
    }

    /// <summary>
    /// Decode rows of a GQA group of 7 heads (Qwen2.5's 14 / 2 at head size 64, here one KV head) over ~1,000-key contexts: on Metal launches of up
    /// to 16 rows take the decode attention's few-row form (one head per workgroup, 128-key ranges), larger ones the whole group with
    /// 512-key ranges (#1005); 18 rows (the full form, two ranges per row), 12 and 1 (the few-row form, several ranges per row).
    /// </summary>
    [Theory]
    [InlineData("f16")]
    [InlineData("q8_0")]
    public void SevenHeadGroupDecode(string cacheType)
    {
        const int slots = 18;
        var prompt = Enumerable.Range(0, slots).Select(s => (s, 500 + s % 3 * 20)).ToArray();
        var decode = Enumerable.Range(0, slots).Select(s => (s, 1)).ToArray();
        var twelve = Enumerable.Range(0, 12).Select(s => (s, 1)).ToArray();
        var one = new[] { (slots - 1, 1) };
        var script = new List<(int Slot, int Tokens)[]> { prompt, prompt, decode, twelve, one, decode };
        Check(cacheType, 64, 64, 7, 1, slots, 1152, slots * 1152 / BlockSize, script, resetStep: -1, maxTokens: slots * 540);
    }

    /// <summary>
    /// Prompt runs of several sequences against long caches (#1362): from n_past 4,096 on, <c>fe</c>'s causal blocks of each run split
    /// their keys into ranges of about 4,096 (FE_KCHUNK, grid z = runs x ranges), merged by the combine, which finds each row's block in
    /// the runs table and skips the rows of one-range blocks; runs of different lengths and contexts in one step (slot 0 up to 3 ranges,
    /// slot 1 up to 2, slot 2 one), contiguous and paged caches, head sizes 256 (64-row blocks, Qwen3.8's) and 128, then decode rows.
    /// </summary>
    [Theory]
    [InlineData("f16", 256, 8, 2, BlockSize)]
    [InlineData("f16", 256, 8, 2, 0)]
    [InlineData("f16", 128, 8, 2, BlockSize)]
    [InlineData("q8_0", 256, 4, 1, BlockSize)]
    public void ManySequencesLongContextPrompts(string cacheType, int D, int Hq, int Hkv, int blockSize)
    {
        const int slots = 3, slotContext = 10240;
        var script = new List<(int Slot, int Tokens)[]>
        {
            new[] { (0, 2048), (1, 2048) },
            new[] { (0, 2048), (1, 1024), (2, 300) },
            new[] { (0, 2048), (1, 2048), (2, 1) },
            new[] { (0, 2048), (1, 700), (2, 100) },
            new[] { (0, 1500), (2, 1), (1, 1) },
            new[] { (0, 1), (1, 1), (2, 1) },
        };
        Check(cacheType, D, D, Hq, Hkv, slots, slotContext, slots * slotContext / BlockSize, script, resetStep: -1, maxTokens: 4160, blockSize: blockSize);
    }

    /// <summary>
    /// Mixed steps against a long cache (#1362): decode rows of 71 sequences next to a prompt chunk of slot 0 at n_past 8,192 (and one of
    /// 100 rows after it), whose <c>fe</c> blocks take the key ranges of the prompt-only steps before (the mixed flash variant with
    /// MIX_RUN), merged by the combine's mixed form, which leaves the decode kernel's rows alone; then decode rows of every sequence.
    /// </summary>
    [Theory]
    [InlineData("f16", 256, 8, 2)]
    [InlineData("f16", 128, 16, 4)]
    public void MixedStepsLongContext(string cacheType, int D, int Hq, int Hkv)
    {
        const int slots = 72, slotContext = 8704;
        var prompt = new[] { (0, 2048) };
        var mixed = Enumerable.Range(0, slots).Select(s => (s, s == 0 ? 300 : 1)).ToArray();
        var mixedShort = Enumerable.Range(0, slots).Select(s => (s, s == 0 ? 100 : 1)).ToArray();
        var decode = Enumerable.Range(0, slots).Select(s => (s, 1)).ToArray();
        var script = new List<(int Slot, int Tokens)[]> { prompt, prompt, prompt, prompt, mixed, mixedShort, decode };
        Check(cacheType, D, D, Hq, Hkv, slots, slotContext, slotContext / BlockSize + slots * 2, script, resetStep: -1, maxTokens: 2048);
    }

    /// <summary>
    /// Mixed steps whose decode rows split their keys by the step's runs (#1762, attention.slang <c>DEC_MIX_PARTS</c>): <paramref name="decodeRows"/>
    /// decode rows of 600-700 keys next to a prompt chunk of 96 and one of 200 rows (beyond the decode kernel's 64 rows: the
    /// mixed form, its decode half in several key ranges per row, merged by the mixed combine before the flash half runs), then decode rows
    /// of every sequence. Head size 256 with 24 / 4 heads is Qwen3.8's. On CUDA the f16 / q8_0 cases run the hand-written decode kernel
    /// (#1909), which splits only while the runs' blocks stay under a quarter of the SMs (<c>DEC_MIX_ONE_RANGE_WG</c>): the 4-row cases.
    /// </summary>
    [Theory]
    [InlineData("f16", 256, 24, 4, 16)]
    [InlineData("q8_0", 256, 24, 4, 16)]
    [InlineData("f8e4m3_b32", 256, 24, 4, 16)]   // FP8 rows at head size 256: fa_mqa on CUDA (f16 / q8_0 take the hand-written decode kernel there)
    [InlineData("f16", 128, 16, 4, 16)]
    [InlineData("f16", 64, 8, 2, 16)]
    [InlineData("f16", 256, 24, 4, 4)]
    [InlineData("q8_0", 256, 24, 4, 4)]
    [InlineData("f16", 128, 16, 4, 4)]
    [InlineData("f16", 64, 8, 2, 4)]
    public void MixedStepsSplitDecodeRows(string cacheType, int D, int Hq, int Hkv, int decodeRows)
    {
        // Vulkan's FP8 cache rows already miss the oracle's tolerance in the prompt steps (#1287, also ManySequencesLongContextsDecode).
        Assert.SkipWhen(cacheType == "f8e4m3_b32" && TestSwitches.Provider == "vulkan", "Vulkan FP8 cache prompt rows: #1287");
        const int slotContext = 1024;
        int slots = decodeRows + 1;
        var prompt = Enumerable.Range(0, decodeRows).Select(s => (s, 300 + s * 7)).ToArray();
        var mixed = Enumerable.Range(0, slots).Select(s => (s, s == decodeRows ? 96 : 1)).ToArray();
        var mixedLong = Enumerable.Range(0, slots).Select(s => (s, s == decodeRows ? 200 : 1)).ToArray();
        var decode = Enumerable.Range(0, slots).Select(s => (s, 1)).ToArray();
        var script = new List<(int Slot, int Tokens)[]> { prompt, prompt, mixed, mixedLong, decode };
        Check(cacheType, D, D, Hq, Hkv, slots, slotContext, slots * slotContext / BlockSize, script, resetStep: -1, maxTokens: prompt.Sum(p => p.Item2));
    }

    /// <summary>
    /// A prompt's rows give the same bits in the session and the batch decoder past 4,096 keys (#1362): the single-sequence graph against
    /// its multi-sequence form (contiguous caches, the prompt in slot 1 next to a short run of slot 0 in each step), both with
    /// <c>fe</c>'s adaptive key ranges merged by the combine.
    /// </summary>
    [Fact]
    public void LongPromptRowsMatchTheSession()
    {
        Gpu.Require();
        const int D = 256, Hq = 8, Hkv = 2, slots = 2, slotContext = 10240;
        int[] chunks = [2048, 2048, 2048, 2048, 1500];
        var tg = new TG();
        var qi = tg.InF("q", TG.T, Hq, D);
        var ki = tg.InF("k", TG.T, Hkv, D);
        var vi = tg.InF("v", TG.T, Hkv, D);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.RuntimeScalar("n_past");
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, vc], Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("offset", "n_past"))));
        var single = tg.B.Build();
        var multi = MultiSequence.Transform(single, slots).Graph;
        Value In(string name) => multi.Inputs.Single(v => v.Name == name);

        int total = chunks.Sum();
        var q = Rnd.F((long)total * Hq * D, 31, 4f);
        var k = Rnd.F((long)total * Hkv * D, 32);
        var v = Rnd.F((long)total * Hkv * D, 33);
        const int other = 3;   // slot 0's rows of each step (one short run before the prompt's)
        var sessionSteps = new List<Step>();
        var batchSteps = new List<Step>();
        int past = 0;
        foreach (var (c, i) in chunks.Select((c, i) => (c, i)))
        {
            long qa = (long)past * Hq * D, qb = (long)(past + c) * Hq * D, ka = (long)past * Hkv * D, kb = (long)(past + c) * Hkv * D;
            sessionSteps.Add(new Step(c, past, (qi, q[(int)qa..(int)qb]), (ki, k[(int)ka..(int)kb]), (vi, v[(int)ka..(int)kb])));
            int rows = other + c;
            var seqRows = new int[rows * 4];
            for (int r = 0; r < rows; r++)
            {
                bool prompt = r >= other;
                seqRows[r * 4] = prompt ? 1 : 0;
                seqRows[r * 4 + 1] = prompt ? past + r - other : i * other + r;
                seqRows[r * 4 + 2] = prompt ? c : other;
                seqRows[r * 4 + 3] = prompt ? 1 : 0;
            }

            int[] runs = [0, 0, other, i * other, 1, other, c, past];
            float[] Join(float[] head, float[] tail) => [.. head, .. tail];
            batchSteps.Add(new Step(rows, 0,
                (In("q"), Join(Rnd.F((long)other * Hq * D, 40 + i), q[(int)qa..(int)qb])),
                (In("k"), Join(Rnd.F((long)other * Hkv * D, 50 + i), k[(int)ka..(int)kb])),
                (In("v"), Join(Rnd.F((long)other * Hkv * D, 60 + i), v[(int)ka..(int)kb])),
                (In(MultiSequence.RowsInput), seqRows),
                (In("sequence_runs"), runs)) { Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = 2 } });
            past += c;
        }

        var session = Diff.RunVulkan(single, sessionSteps, 2048, slotContext);
        var batch = Diff.RunVulkan(multi, batchSteps, 2048 + other, (long)slots * slotContext);
        for (int i = 0; i < chunks.Length; i++)
        {
            var mine = batch[i].AsSpan(other * Hq * D);
            Assert.True(session[i].AsSpan().SequenceEqual(mine), $"step {i} ({chunks[i]} rows at n_past {chunks.Take(i).Sum()}): the batch decoder's rows differ from the session's");
        }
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
        // "f8e4m3*": f8e4m3 caches with static per-tensor scales (#1975; the codes are of k / 0.0371 and v / 2.75).
        bool scaled = cacheType.EndsWith('*');
        var type = DataType.Get(cacheType.TrimEnd('*'));
        var kc = tg.State("kc", type, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        if (scaled)
        {
            kc.State!.KvScale = 0.0371f;
        }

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
            if (scaled)
            {
                vc.State!.KvScale = 2.75f;
            }

            tg.B.CacheWrite(vc, vi);
        }

        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, vc], Attributes.From([.. attrs])));
        bool paged = blockSize > 0;
        var g = paged ? MultiSequence.Transform(tg.B.Build(), slots, blockSize, slotContext / blockSize).Graph : MultiSequence.Transform(tg.B.Build(), slots).Graph;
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
                while (paged && owned[slot].Count * blockSize < length[slot] + n)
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

            var inputs = new List<(Value, Array)>
            {
                (In("q"), Rnd.F((long)rows * Hq * D, seed++, 4f)),
                (In("k"), Rnd.F((long)rows * Hkv * D, seed++)),
                (In(MultiSequence.RowsInput), seqRows),
                (In("sequence_runs"), runs),
            };
            if (paged)
            {
                var table = new int[slots * (slotContext / blockSize)];
                Array.Fill(table, -1);
                for (int s = 0; s < slots; s++)
                {
                    for (int j = 0; j < owned[s].Count; j++)
                    {
                        table[s * (slotContext / blockSize) + j] = owned[s][j];
                    }
                }

                inputs.Add((In(MultiSequence.BlockTableInput), table));
            }

            if (!latent)
            {
                inputs.Add((In("v"), Rnd.F((long)rows * Hkv * D, seed++)));
            }

            steps.Add(new Step(rows, 0, [.. inputs]) { Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = step.Length } });
        }

        var (atol, rtol) = cacheType switch { "q8_0" => (5e-3, 1e-2), "f8e4m3_b32" => (1e-2, 2e-2), "q4_0" => (3e-2, 5e-2), _ => (2e-3, 5e-3) };
        Diff.Check("CachedAttention.paged", g, steps, atol: atol, rtol: rtol, maxTokens: maxTokens, ctx: paged ? poolBlocks * blockSize : (long)slots * slotContext,
            what: $"{cacheType} D={D} v_dims={valueDims} Hq={Hq} Hkv={Hkv}");
    }
}
