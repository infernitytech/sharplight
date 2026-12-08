using System.Globalization;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// #1779: in plain compiles the dual gate / up FP8 pair stores down's E4M3 rows (<c>QOUT</c> of <c>gemm_fp8_tma.cu</c>) only at the steps
/// whose tile-pair walk takes no costly extra wave (<c>GraphLowerer.Fp8StoreServes</c>), a set of row counts that is not one range. At
/// every step exactly one of the store and the f32 dual form must run, and down's quantize_fp8 must run exactly where the store does not
/// (else down reads stale or unwritten E4M3 rows); since #2348 the decode forms' store (<c>GraphLowerer.Fp8DecodeStoreMaxRows</c>) counts as
/// one of the pair's forms and as a writer of those rows. Checked row by row for Qwen3-8B's MLP on Blackwell SM counts; lowered through NVRTC
/// without a device.
/// </summary>
public sealed class Fp8StoreWaveRuleCodeTests
{
    private const int K = 4096;
    private const int Inner = 12288;
    private const int Rows = 2048;

    [Theory]
    [InlineData(170)]
    [InlineData(188)]
    [InlineData(82)]
    public void StoreAndQuantizationCoverComplementarySteps(int sms)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.Fp8StoreMinRows is null, "SHARPLIGHT_FP8_QSTORE_MIN_ROWS is set");
        const int ComputeCapability = 120;
        var tg = new TG();
        var fp8 = DataType.F8E4M3_B128;
        var input = tg.InF("x", TG.T, K);
        Value Weight(string name, int n, int k, int seed) => tg.W(name, fp8, new Shape(n, k), Rnd.WeightBytes(fp8, (long)n * k, seed, 0.05f));
        var gate = tg.B.MatMul(input, Weight("wg", Inner, K, 83));
        var up = tg.B.MatMul(input, Weight("wu", Inner, K, 84));
        var down = tg.B.MatMul(tg.B.Mul(tg.B.Silu(gate), up), Weight("wd", K, Inner, 85));
        tg.B.Output("d", down);
        var graph = GraphOptimizer.Default.Optimize(tg.B.Build()).Graph;
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [.. graph.Inputs], Outputs = [.. graph.Outputs.Values], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(ComputeCapability)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            // A 12.x device on a CUDA 12.9+ driver also has the block-scaled MMA and setmaxnreg (CudaDeviceProperties.Features).
            Features = DeviceFeatures.Effective(new HashSet<string>(CudaDeviceProperties.FeaturesFor(ComputeCapability)) { DeviceFeatures.BlockScaledFp8, DeviceFeatures.RegisterReallocation }),
            MaxSharedMemory = 101376,
            ComputeUnits = sms,
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows, MatrixPrecision = MatrixPrecision.Fast },
        });

        string all = string.Join("; ", program.Launches.Select(l => l.Name));
        // The prompt tiles' store (QOUT), and since #2348 the decode forms' store (gemm_fp8_decode.cu's rows: "e4m3 out decode").
        static bool DecodeStore(string name) => name.Contains("e4m3 out decode", StringComparison.Ordinal) || name.Contains("tail-split e4m3 out", StringComparison.Ordinal);
        var store = program.Launches.Where(l => l.Name.Contains("matmul2", StringComparison.Ordinal) && l.Name.Contains("e4m3 out", StringComparison.Ordinal)
            && !DecodeStore(l.Name)).ToList();
        var decodeStore = program.Launches.Where(l => l.Name.Contains("matmul2", StringComparison.Ordinal) && DecodeStore(l.Name)).ToList();
        var dual = program.Launches.Where(l => l.Name.Contains("matmul2", StringComparison.Ordinal) && !l.Name.Contains("e4m3 out", StringComparison.Ordinal)
            && !l.Name.Contains("x→", StringComparison.Ordinal)).ToList();
        var downQuantize = program.Launches.Where(l => l.Name.Contains($"[{Inner}→{K}]", StringComparison.Ordinal) && l.Name.EndsWith("x→fp8", StringComparison.Ordinal)).ToList();
        Assert.True(store.Count == 1, all);
        Assert.NotEmpty(dual);
        var downFp8 = program.Launches.Where(l => l.Name.Contains($"[{Inner}→{K}]", StringComparison.Ordinal) && l.Name.Contains(" fp8", StringComparison.Ordinal)
            && !l.Name.Contains("x→", StringComparison.Ordinal)).ToList();
        // Down quantizes x for its prompt-sized FP8 GEMM and, since #2193, for the 2-8-row skinny batches on gemm_fp8_decode (its own
        // x→fp8 launch); the row walk below checks that some quantize_fp8 runs wherever down reads E4M3 codes the store did not write.
        Assert.True(downQuantize.Count is 1 or 2, all);
        Assert.NotEmpty(downFp8);

        // The rule: P = ceil(rows / 128) · N / 128 pairs on S SMs take 2 · ceil(P / S) f32-unit waves against the f32 walk's ceil(2 P / S);
        // the store runs where those agree or where the f32 walk has 12 waves or more.
        bool Expected(long rows)
        {
            long pairs = (rows + 127) / 128 * (Inner / 128);
            long unitWaves = (2 * pairs + sms - 1) / sms;
            return 2 * ((pairs + sms - 1) / sms) <= unitWaves || unitWaves >= 12;
        }

        var failures = new List<string>();
        int stored = 0;
        int skipped = 0;
        for (long rows = 1; rows <= Rows; rows++)
        {
            var bindings = new Bindings(new Dictionary<string, long> { ["T"] = rows });
            bool storeRuns = store.Any(l => l.Variants.Any(v => v.When(bindings)));
            bool decodeStoreRuns = decodeStore.Any(l => l.Variants.Any(v => v.When(bindings)));
            bool dualRuns = dual.Any(l => l.Variants.Any(v => v.When(bindings)));
            bool quantizes = downQuantize.Any(l => l.Variants.Any(v => v.When(bindings)));
            bool downReadsCodes = downFp8.Any(l => l.Variants.Any(v => v.When(bindings)));
            // Exactly one form of the pair runs, and down's FP8 GEMM reads E4M3 rows that exactly one of the stores and quantize_fp8 wrote.
            bool written = storeRuns || decodeStoreRuns;
            bool codesWrong = downReadsCodes ? written == quantizes : written;
            int forms = (storeRuns ? 1 : 0) + (decodeStoreRuns ? 1 : 0) + (dualRuns ? 1 : 0);
            if (forms != 1 || codesWrong || (storeRuns && !Expected(rows)) || (rows > 512 && Expected(rows) && !storeRuns) || (decodeStoreRuns && rows > 64))
            {
                failures.Add(string.Create(CultureInfo.InvariantCulture,
                    $"{rows} rows: store {storeRuns}, decode store {decodeStoreRuns}, f32 dual {dualRuns}, down fp8 {downReadsCodes}, down quantize_fp8 {quantizes}, rule {Expected(rows)}"));
            }

            if (storeRuns)
            {
                stored++;
            }
            else if (rows > 512)
            {
                skipped++;
            }
        }

        Assert.True(failures.Count == 0, string.Join("\n", failures.Take(20)));
        Assert.True(stored > 0, "the store never runs");
        TestContext.Current.SendDiagnosticMessage(string.Create(CultureInfo.InvariantCulture, $"{sms} SMs: store at {stored} of {Rows} steps, off at {skipped} steps above 512 rows"));
    }
    /// <summary>
    /// On the device: a step the store skips, run after a store step on other inputs, reads quantize_fp8's fresh rows, not the store's
    /// stale ones, so it gives the same bits as before the store step. The row counts are picked by the rule on the device's SM count.
    /// </summary>
    [Fact]
    public void StepsWithoutTheStoreAfterStoreStepsReadFreshRows()
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.Fp8StoreMinRows is null, "SHARPLIGHT_FP8_QSTORE_MIN_ROWS is set");
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        Assert.SkipUnless(device.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp8) && device.EnabledFeatures.Contains(DeviceFeatures.TensorCopies),
            "No block-scaled FP8 MMA on this device.");

        var tg = new TG("cuda-fp8-store-wave-rule");
        var fp8 = DataType.F8E4M3_B128;
        var input = tg.InF("x", TG.T, K);
        Value Weight(string name, int n, int k, int seed) => tg.W(name, fp8, new Shape(n, k), Rnd.WeightBytes(fp8, (long)n * k, seed, 0.05f));
        var gate = tg.B.MatMul(input, Weight("wg", Inner, K, 83));
        var up = tg.B.MatMul(input, Weight("wu", Inner, K, 84));
        tg.B.Output("d", tg.B.MatMul(tg.B.Mul(tg.B.Silu(gate), up), Weight("wd", K, Inner, 85)));
        var graph = tg.B.Build();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows },
            DeviceReserveBytes = 0,
        });

        var cuda = model.Segments.OfType<CudaSegment>().ToArray();
        (float[] Values, bool Stored) Run(int rows, int seed)
        {
            var x = Rnd.F((long)rows * K, seed, 2f);
            model.SetInput(graph.Inputs.Single(), MemoryMarshal.AsBytes(x.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            model.Run(parameters);
            bool stored = cuda.Any(c => c.ProfileData.Keys.Any(key => key.Contains("e4m3 out", StringComparison.Ordinal)));
            foreach (var segment in cuda)
            {
                segment.Profile = false;
            }

            var values = new float[(long)rows * K];
            model.GetOutput<float>("d", values);
            return (values, stored);
        }

        // 128-row bands from 129 rows up: find one band with the store and one without.
        var bands = Enumerable.Range(2, Rows / 128 - 1).Select(b => b * 128).ToArray();
        var stored = new Dictionary<int, bool>();
        int? with = null;
        int? without = null;
        foreach (int rows in bands)
        {
            stored[rows] = Run(rows, 1).Stored;
            if (stored[rows])
            {
                with ??= rows;
            }
            else
            {
                without ??= rows;
            }

            if (with is not null && without is not null)
            {
                break;
            }
        }

        TestContext.Current.SendDiagnosticMessage(string.Join(", ", stored.Select(p => $"{p.Key}: {(p.Value ? "store" : "quantize_fp8")}")));
        Assert.True(with is not null, "no step stores E4M3 rows");
        Assert.SkipWhen(without is null, "every step stores E4M3 rows on this device's SM count");
        var before = Run(without!.Value, 7);
        var store = Run(with!.Value, 8);
        var after = Run(without.Value, 7);
        Assert.True(store.Stored && !before.Stored && !after.Stored);
        int differing = 0;
        for (long i = 0; i < before.Values.Length; i++)
        {
            if (BitConverter.SingleToUInt32Bits(before.Values[i]) != BitConverter.SingleToUInt32Bits(after.Values[i]))
            {
                differing++;
            }
        }

        Assert.True(differing == 0, string.Create(CultureInfo.InvariantCulture,
            $"{differing} of {before.Values.Length} outputs of the {without}-row step differ after the {with}-row step that stored E4M3 rows"));
    }
}
