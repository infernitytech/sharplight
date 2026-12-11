using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Runtime.Experts;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Core.Tests.Tasks;

/// <summary>
/// The load options of #1081: one home per setting (context length, KV cache and recurrent state types on <see cref="TaskLoadOptions"/>, not on
/// <see cref="TaskLoadOptions.Adapter"/>), the precision folded into <see cref="MatrixPrecision"/>, the typed expert options and the one way
/// on / off toggles parse.
/// </summary>
public class LoadOptionsTests
{
    [Fact]
    public void LoadAdapter_TakesContextKvAndRecurrentTypesFromTheLoadOptions()
    {
        Assert.SkipWhen(FeatureToggles.Peek("SHARPLIGHT_RECURRENT_STATE") is { Length: > 0 }, "SHARPLIGHT_RECURRENT_STATE overrides the recurrent state type");
        var plain = new LlmLoadOptions().LoadAdapter();
        Assert.Equal(8192, plain.ContextLength);
        Assert.Equal(DataType.F16, plain.KvCacheType);
        Assert.False(plain.RequireKvCacheType);
        Assert.Equal(DataType.F32, plain.RecurrentStateType);

        var set = new TaskLoadOptions
        {
            ContextLength = 2048,
            KvCacheType = DataType.Q8_0,
            RecurrentStateType = DataType.F16,
            Adapter = { PackageGraphs = PackageGraphs.Stored, OptimizeGraphs = false },
        }.LoadAdapter();
        Assert.Equal(2048, set.ContextLength);
        Assert.Equal(DataType.Q8_0, set.KvCacheType);
        Assert.True(set.RequireKvCacheType);
        Assert.Equal(DataType.F16, set.RecurrentStateType);
        Assert.Equal(PackageGraphs.Stored, set.PackageGraphs);
        Assert.False(set.OptimizeGraphs);

        Assert.Equal(512, new TaskLoadOptions().LoadAdapter(contextLength: 512).ContextLength);
    }

    [Fact]
    public void ReducedPrecision_DefaultsRecurrentStatesToBf16UnlessSet()
    {
        Assert.SkipWhen(FeatureToggles.Peek("SHARPLIGHT_RECURRENT_STATE") is { Length: > 0 }, "SHARPLIGHT_RECURRENT_STATE overrides the recurrent state type");
        Assert.SkipWhen(FeatureToggles.Peek("SHARPLIGHT_MATRIX_PRECISION") is { Length: > 0 }, "SHARPLIGHT_MATRIX_PRECISION overrides the precision");
        Assert.Equal(DataType.BF16, new TaskLoadOptions { MatrixPrecision = MatrixPrecision.Reduced }.LoadAdapter().RecurrentStateType);
        Assert.Equal(DataType.F32, new TaskLoadOptions { MatrixPrecision = MatrixPrecision.Reduced, RecurrentStateType = DataType.F32 }.LoadAdapter().RecurrentStateType);
        Assert.Equal(DataType.F32, new TaskLoadOptions { MatrixPrecision = MatrixPrecision.Fast }.LoadAdapter().RecurrentStateType);
        Assert.True(new CompileOptions { MatrixPrecision = MatrixPrecision.Reduced }.AllowReducedPrecision);
        Assert.False(new CompileOptions { MatrixPrecision = MatrixPrecision.Fast }.AllowReducedPrecision);
    }

    [Fact]
    public void Bf16ConvWindows_SetsTheWindowTypeApartFromTheRecurrentState()
    {
        Assert.SkipWhen(FeatureToggles.Peek("SHARPLIGHT_RECURRENT_STATE") is { Length: > 0 }, "SHARPLIGHT_RECURRENT_STATE overrides the recurrent state type");
        Assert.SkipWhen(FeatureToggles.Peek("SHARPLIGHT_CONV_WINDOW_BF16") is { Length: > 0 }, "SHARPLIGHT_CONV_WINDOW_BF16 overrides the option");
        Assert.SkipWhen(FeatureToggles.Peek("SHARPLIGHT_MATRIX_PRECISION") is { Length: > 0 }, "SHARPLIGHT_MATRIX_PRECISION overrides the precision");
        static AdapterOptions Adapter(bool? windows, MatrixPrecision precision = MatrixPrecision.Strict, DataType? state = null)
            => new TaskLoadOptions { MatrixPrecision = precision, RecurrentStateType = state, Performance = new PerformanceOptions { Bf16ConvWindows = windows } }.LoadAdapter();

        // Null (Q104 option A): the windows take the recurrent state type.
        Assert.Null(Adapter(null).ConvWindowType);
        Assert.Equal(DataType.F32, Adapter(null).WindowType);
        Assert.Equal(DataType.BF16, Adapter(null, MatrixPrecision.Reduced).WindowType);
        // True (option B): bf16 windows at Strict beside the f32 state; a 16-bit state keeps its own type for both.
        var strict = Adapter(true);
        Assert.Equal(DataType.F32, strict.RecurrentStateType);
        Assert.Equal(DataType.BF16, strict.ConvWindowType);
        Assert.Equal(DataType.BF16, strict.WithContext(512).WindowType);
        Assert.Null(Adapter(true, MatrixPrecision.Reduced).ConvWindowType);
        Assert.Equal(DataType.F16, Adapter(true, state: DataType.F16).WindowType);
        // False: f32 windows beside a 16-bit state.
        var reduced = Adapter(false, MatrixPrecision.Reduced);
        Assert.Equal(DataType.BF16, reduced.RecurrentStateType);
        Assert.Equal(DataType.F32, reduced.WindowType);
        Assert.Null(Adapter(false).ConvWindowType);
    }

    [Fact]
    public void LoadAdapter_RejectsTheLoadSettingsOnTheAdapter()
    {
        Assert.Throws<ArgumentException>(() => new TaskLoadOptions { Adapter = new AdapterOptions { ContextLength = 4096 } }.LoadAdapter());
        Assert.Throws<ArgumentException>(() => new TaskLoadOptions { Adapter = new AdapterOptions { KvCacheType = DataType.Q4_0 } }.LoadAdapter());
        Assert.Throws<ArgumentException>(() => new TaskLoadOptions { Adapter = new AdapterOptions { RecurrentStateType = DataType.BF16 } }.LoadAdapter());
        Assert.Throws<ArgumentException>(() => new TaskLoadOptions { Adapter = new AdapterOptions { ConvWindowType = DataType.BF16 } }.LoadAdapter());
    }

    [Fact]
    public void OptionInitializers_ReadNoEnvironment()
    {
        Assert.Equal(MatrixPrecision.Strict, new CompileOptions().MatrixPrecision);
        Assert.Null(new PlacementOptions { Devices = [], Compile = new CompileOptions() }.SegmentReserveBytes);
        Assert.True(new CompileOptions().WeightWarmup);
        Assert.Null(new CompileOptions().TimingLog);
    }

    [Fact]
    public void LoadTiming_WritesToTheLoadsLog()
    {
        Assert.SkipWhen(FeatureToggles.Peek("SHARPLIGHT_LOAD_TIMING") is { Length: > 0 }, "SHARPLIGHT_LOAD_TIMING overrides the option");
        var lines = new List<string>();
        Assert.Null(new TaskLoadOptions { Log = lines.Add }.CompileTimingLog());
        var log = new TaskLoadOptions { Log = lines.Add, LoadTiming = true }.CompileTimingLog();
        Assert.NotNull(log);
        log("[load] x");
        Assert.Equal(["[load] x"], lines);
    }

    [Fact]
    public void WeightStorage_MapsToTheHalfMatrixConversion()
    {
        Assert.False(HalfPrecisionMatrices.Enabled(WeightStorage.Stored, []));
        Assert.True(HalfPrecisionMatrices.Enabled(WeightStorage.Half, []));
        Assert.False(HalfPrecisionMatrices.Enabled(WeightStorage.HalfOnGpu, []));
        Assert.Equal(WeightStorage.Stored, new TaskLoadOptions().WeightStorage);
    }

    [Fact]
    public void BlockScaledFp8_IsADisabledFeature()
    {
        Assert.SkipWhen(FeatureToggles.Peek("SHARPLIGHT_FP8_BLOCK_SCALED") is { Length: > 0 }, "SHARPLIGHT_FP8_BLOCK_SCALED overrides the option");
        Assert.DoesNotContain(DeviceFeatures.BlockScaledFp8, new TaskLoadOptions().CompileDisabledFeatures());
        Assert.Contains(DeviceFeatures.BlockScaledFp8, new TaskLoadOptions { DisabledFeatures = { DeviceFeatures.BlockScaledFp8 } }.CompileDisabledFeatures());
    }

    [Fact]
    public void ExpertStore_TakesTheTypedExpertOptions()
    {
        Assert.SkipWhen(FeatureToggles.Peek("SHARPLIGHT_EXPERT_READER") is { Length: > 0 } || FeatureToggles.Peek(ExpertStore.HostReserveVariable) is { Length: > 0 }
            || FeatureToggles.Peek("SHARPLIGHT_EXPERT_CACHE_POLICY") is { Length: > 0 } || FeatureToggles.Peek("SHARPLIGHT_EXPERT_READ_DEPTH") is { Length: > 0 },
            "an expert toggle overrides the options");
        using var store = ExpertStore.Create(new ExpertOptions
        {
            Reader = ExpertReaderKind.Threads,
            ReadDepth = 3,
            HostReserveBytes = 1L << 30,
            CachePolicy = ExpertCachePolicy.SegmentedLru,
            PredictionLayers = 2,
            PrefillOnDevices = false,
        }, log: null);
        Assert.StartsWith("threads", store.ReaderName, StringComparison.Ordinal);
        Assert.Equal(3, store.ReadDepth);
        Assert.Equal(1L << 30, store.HostReserveBytes);
        Assert.Equal(ExpertCachePolicy.SegmentedLru, store.CachePolicy);
        Assert.Equal(2, store.PredictionLayers);
        Assert.False(store.PrefillsOnDevices);

        using var defaults = ExpertStore.Create(new ExpertOptions(), log: null);
        Assert.Equal(ExpertStore.DefaultHostReserveBytes, defaults.HostReserveBytes);
        Assert.Equal(ExpertCachePolicy.Frequency, defaults.CachePolicy);
        Assert.Throws<ArgumentOutOfRangeException>(() => ExpertStore.Create(new ExpertOptions { ReadDepth = 0 }, log: null));
        Assert.Throws<ArgumentOutOfRangeException>(() => ExpertStore.Create(new ExpertOptions { PredictionLayers = 3 }, log: null));
    }

    [Fact]
    public void ReadBool_ParsesOneVocabulary()
    {
        // Distinct names: a toggle read with one value cannot be set to another.
        (string Value, bool? Expected)[] cases =
            [("1", true), ("true", true), ("ON", true), (" yes ", true), ("0", false), ("False", false), ("off", false), ("no", false), ("maybe", null), ("", null)];
        for (int i = 0; i < cases.Length; i++)
        {
            string name = $"SHARPLIGHT_TEST_1081_BOOL_{i}";
            FeatureToggles.Set(name, cases[i].Value);
            Assert.Equal(cases[i].Expected, FeatureToggles.ReadBool(name));
        }

        Assert.Null(FeatureToggles.ReadBool("SHARPLIGHT_TEST_1081_BOOL_UNSET"));
    }
}
