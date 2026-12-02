using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Vortice.Vulkan;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The Android Vulkan capability profiles (#710, <see cref="VulkanMobileProfiles"/>) without a phone or a driver: every kernel an LLM
/// decoder layer (quantized and f16 weights, prompt and decode rows, cached attention) and a small ONNX-style vision graph need
/// lowers for each class, and its SPIR-V stays within the class's limits — no cooperative matrix, f16 arithmetic and integer dot
/// products only where the profile has them, workgroups within <c>max_workgroup_threads</c>, shared memory within the class's.
/// Plus the per-driver workaround table's mechanism (<see cref="VulkanDriverWorkarounds"/>).
/// </summary>
public sealed class AndroidProfileTests
{
    public static TheoryData<string, bool> Classes()
    {
        var data = new TheoryData<string, bool>();
        foreach (var mobile in VulkanMobileProfiles.All)
        {
            data.Add(mobile.Id, false);
            data.Add(mobile.Id, true);
        }

        return data;
    }

    [Fact]
    public void ProviderListsTheAndroidClasses()
    {
        var provider = new VulkanProvider();
        Assert.Equal(VulkanMobileProfiles.All.Select(c => "vulkan:" + c.Id), provider.KnownDevices.Select(d => d.QualifiedId));
        var sizes = VulkanMobileProfiles.All.Select(c => c.SubgroupSize).ToHashSet();
        Assert.Contains(16, sizes);
        Assert.Contains(128, sizes);
        foreach (var known in provider.KnownDevices)
        {
            var profile = provider.CreateKnownProfile(known.Id);
            Assert.True(provider.CanCompileFor(profile));
            Assert.Equal(known.Name, profile.Name);
            Assert.Equal([DeviceFeatures.SubgroupOps], profile.Features);
            Assert.Equal("False", profile.Properties["cross_workgroup_fences"]);
            // No sparse binding: weights above the baseline's largest allocation are split at placement (#747).
            using (var device = new VulkanProfileDevice(profile, new DeviceOptions()))
            {
                Assert.Equal(VulkanMobileProfiles.BaselineMaxAllocation, ((IComputeDevice)device).LargestWeightBuffer);
            }

            Assert.Equal(DeviceProfile.FromJson(profile.ToJson()).ToJson(), profile.ToJson());
        }

        var options = new KnownDeviceOptions();
        options.OptionalFeatures.Add(DeviceFeatures.Float16);
        options.OptionalFeatures.Add(DeviceFeatures.IntDot);
        Assert.Equal([DeviceFeatures.Float16, DeviceFeatures.IntDot, DeviceFeatures.SubgroupOps], provider.CreateKnownProfile("ANDROID-MALI", options).Features);
        options.OptionalFeatures.Add(DeviceFeatures.MatrixF16);
        Assert.Throws<ArgumentException>(() => provider.CreateKnownProfile("android-mali", options));
        Assert.Throws<ArgumentException>(() => provider.CreateKnownProfile("rtx-4090"));
        Assert.Contains(provider.KnownDevices, d => new ExecutionProviderCatalog([provider]).KnownDevices().Contains(d));
    }

    /// <summary>All kernels of the LLM and vision graphs lower and compile for the class, within its limits.</summary>
    [Theory]
    [MemberData(nameof(Classes))]
    public void KernelsLowerWithinTheClassLimits(string id, bool optionalFeatures)
    {
        var provider = new VulkanProvider();
        var options = new KnownDeviceOptions();
        if (optionalFeatures)
        {
            options.OptionalFeatures.UnionWith(VulkanMobileProfiles.OptionalFeatures);
        }

        var profile = provider.CreateKnownProfile(id, options);
        int maxThreads = int.Parse(profile.Properties["max_workgroup_threads"]);
        using var device = new VulkanProfileDevice(profile, new DeviceOptions());
        var artifacts = new CompilationArtifacts();
        foreach (var type in new[] { DataType.F16, DataType.Q8_0, DataType.Q4_0, DataType.Q4_K, DataType.Q6_K })
        {
            using (Compile(DecoderLayer(type), device, artifacts))
            {
            }
        }

        using (Compile(VisionGraph(), device, artifacts))
        {
        }

        var code = artifacts.Recorded.Single(s => ArtifactDescriptor.Get(s.Descriptor, ArtifactDescriptorKeys.Tier) == ArtifactTiers.Code);
        Assert.Equal(profile.SubgroupSize.ToString(), ArtifactDescriptor.Get(code.Descriptor, ArtifactDescriptorKeys.Subgroup));
        Assert.True(code.Entries.Count > 20, $"{code.Entries.Count} kernels");
        var forbidden = new HashSet<uint>(CooperativeMatrixCapabilities);
        if (!profile.Features.Contains(DeviceFeatures.Float16))
        {
            forbidden.Add(CapabilityFloat16);
        }

        if (!profile.Features.Contains(DeviceFeatures.IntDot))
        {
            forbidden.UnionWith(DotProductCapabilities);
        }

        var problems = new List<string>();
        foreach (var (key, spirv) in code.Entries)
        {
            var module = SpirvModule.Read(spirv.Span);
            string kernel = device.KernelNames.GetValueOrDefault(key, key);
            foreach (uint capability in module.Capabilities.Where(forbidden.Contains))
            {
                if (capability != CapabilityFloat16 || !KnownFloat16Kernels.Contains(kernel))
                {
                    problems.Add($"{kernel} ({key}): capability {capability}");
                }
            }

            if (module.WorkgroupThreads > maxThreads)
            {
                problems.Add($"{kernel} ({key}): {module.WorkgroupThreads} threads per workgroup");
            }

            if (module.WorkgroupBytes > profile.MaxSharedMemory)
            {
                problems.Add($"{kernel} ({key}): {module.WorkgroupBytes} bytes of shared memory");
            }
        }

        Assert.True(problems.Count == 0, $"{id}: {problems.Count} of {code.Entries.Count} kernels outside the profile:\n" + string.Join("\n", problems.Take(80)));
    }

    [Fact]
    public void WorkaroundsMatchTheirDriversOnly()
    {
        var entry = new VulkanDriverWorkaround
        {
            Id = "test-adreno",
            Reason = "test entry",
            VendorId = VulkanDriverWorkarounds.Qualcomm,
            DriverId = VkDriverId.QualcommProprietary,
            MinDriverVersion = 0x80000000,
            FixedDriverVersion = 0x80100000,
            DeviceNameContains = "adreno (tm) 7",
            DisabledFeatures = [DeviceFeatures.Float16],
            MaxWorkgroupThreads = 256,
            MaxSharedMemory = 16384,
            NoCrossWorkgroupFences = true,
        };
        IReadOnlyList<VulkanDriverWorkaround> table = [entry, entry with { Id = "test-mali", VendorId = VulkanDriverWorkarounds.Arm, DriverId = VkDriverId.ARMProprietary, DeviceNameContains = null, MinDriverVersion = null, FixedDriverVersion = null }];
        Assert.Equal(["test-adreno"], VulkanDriverWorkarounds.For(0x5143, VkDriverId.QualcommProprietary, 0x80000010, "Adreno (TM) 740", table).Select(w => w.Id));
        Assert.Empty(VulkanDriverWorkarounds.For(0x5143, VkDriverId.QualcommProprietary, 0x80100000, "Adreno (TM) 740", table));
        Assert.Empty(VulkanDriverWorkarounds.For(0x5143, VkDriverId.QualcommProprietary, 0x80000010, "Adreno (TM) 650", table));
        Assert.Empty(VulkanDriverWorkarounds.For(0x5143, VkDriverId.MESATurnip, 0x80000010, "Adreno (TM) 740", table));
        Assert.Equal(["test-mali"], VulkanDriverWorkarounds.For(0x13B5, VkDriverId.ARMProprietary, 1, "Mali-G715", table).Select(w => w.Id));
        Assert.Empty(VulkanDriverWorkarounds.For(0x10DE, VkDriverId.NVIDIAProprietary, 1, "NVIDIA GeForce RTX 4090", table));

        var applied = VulkanDriverWorkarounds.For(0x5143, VkDriverId.QualcommProprietary, 0x80000010, "Adreno (TM) 740", table);
        var features = VulkanDriverWorkarounds.Features(new HashSet<string> { DeviceFeatures.SubgroupOps, DeviceFeatures.Float16 }, applied);
        Assert.Equal([DeviceFeatures.SubgroupOps], features);
        Assert.Equal(256u, VulkanDriverWorkarounds.Limit(1024, applied, w => w.MaxWorkgroupThreads));
        Assert.Equal(128u, VulkanDriverWorkarounds.Limit(128, applied, w => w.MaxWorkgroupThreads));
        Assert.Equal(16384u, VulkanDriverWorkarounds.Limit(32768, applied, w => w.MaxSharedMemory));
        Assert.Equal(1024u, VulkanDriverWorkarounds.Limit(1024, [], w => w.MaxWorkgroupThreads));
    }

    [Fact]
    public void TheShippedTableIsWellFormed()
    {
        var ids = new HashSet<string>(StringComparer.Ordinal);
        foreach (var workaround in VulkanDriverWorkarounds.All)
        {
            Assert.True(ids.Add(workaround.Id), $"duplicate id {workaround.Id}");
            Assert.False(string.IsNullOrWhiteSpace(workaround.Reason), workaround.Id);
            Assert.True(workaround.VendorId is not null || workaround.DriverId is not null, $"{workaround.Id} names neither a vendor nor a driver");
            Assert.All(workaround.DisabledFeatures, f => Assert.Contains(f, DeviceFeatures.All));
        }
    }

    /// <summary>
    /// Kernels that declare the SPIR-V <c>Float16</c> capability (shaderFloat16) for f16 weights / caches although the device lacks
    /// <see cref="DeviceFeatures.Float16"/>: Slang declares it for any 16-bit float type, where 16-bit storage alone allows loads,
    /// stores and conversions. A device without shaderFloat16 would refuse these pipelines. Known gap, tracked in a follow-up of #710;
    /// a kernel not listed here must not declare it.
    /// </summary>
    private static readonly HashSet<string> KnownFloat16Kernels = new(StringComparer.Ordinal)
    {
        "matmul.slang:gemm", "matmul.slang:matvec", "matmul_dual.slang:matvec", "rope.slang:rope_row", "attention.slang:main",
        "attention.slang:decode", "data.slang:cache_write", "data.slang:gather",
    };

    // SPIR-V capabilities (spirv.core.grammar.json).
    private const uint CapabilityFloat16 = 9;
    private static readonly uint[] CooperativeMatrixCapabilities = [5357, 5430, 5431, 5432, 5433, 5434, 5439, 6022];
    private static readonly uint[] DotProductCapabilities = [6016, 6017, 6018, 6019];

    private static CompiledModel Compile(ComputeGraph graph, IComputeDevice device, CompilationArtifacts artifacts) => CompiledModel.Compile(graph, new PlacementOptions
    {
        Devices = [new DeviceSlot { Device = device }],
        Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts.For },
        ReservePerDevice = 0,
    });

    /// <summary>A decoder layer with every weight in <paramref name="type"/>: embedding, norms, rotary q / k, cached attention, SwiGLU, head.</summary>
    internal static ComputeGraph DecoderLayer(DataType type)
    {
        const int H = 256, F = 512, Hq = 4, Hkv = 2, D = 64, V = 1024;
        var tg = new TG("android-" + type.Name);
        var ids = tg.In("ids", DataType.I32, TG.T);
        var pos = tg.In("pos", DataType.I32, TG.T, 1);
        var x = tg.B.Gather(tg.RandW("emb", DataType.F16, 0.3f, V, H), ids);
        var n1 = tg.B.RmsNorm(x, tg.RandW("n1", DataType.F32, 1f, H), 1e-6f);
        var rope = Attributes.From(("dims", D), ("base", 10000f), ("style", "neox"));
        var q = tg.B.Emit1("Rope", [tg.B.Reshape(tg.B.MatMul(n1, tg.RandW("wq", type, 0.05f, Hq * D, H)), 0, Hq, D), pos], rope);
        var k = tg.B.Emit1("Rope", [tg.B.Reshape(tg.B.MatMul(n1, tg.RandW("wk", type, 0.05f, Hkv * D, H)), 0, Hkv, D), pos], rope);
        var v = tg.B.Reshape(tg.B.MatMul(n1, tg.RandW("wv", type, 0.05f, Hkv * D, H)), 0, Hkv, D);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, k);
        tg.B.CacheWrite(vc, v);
        var attention = tg.B.Reshape(tg.B.CachedAttention(q, kc, vc, 0.125f), 0, Hq * D);
        var h = tg.B.Add(x, tg.B.MatMul(attention, tg.RandW("wo", type, 0.05f, H, Hq * D)));
        var n2 = tg.B.RmsNorm(h, tg.RandW("n2", DataType.F32, 1f, H), 1e-6f);
        var gate = tg.B.Silu(tg.B.MatMul(n2, tg.RandW("wg", type, 0.05f, F, H)));
        var up = tg.B.MatMul(n2, tg.RandW("wu", type, 0.05f, F, H));
        h = tg.B.Add(h, tg.B.MatMul(tg.B.Mul(gate, up), tg.RandW("wd", type, 0.05f, H, F)));
        var logits = tg.B.MatMul(tg.B.RmsNorm(h, tg.RandW("nf", DataType.F32, 1f, H), 1e-6f), tg.RandW("head", type, 0.05f, V, H));
        tg.B.Output("logits", tg.B.Emit1("Softmax", [logits]));
        return tg.B.Build();
    }

    /// <summary>An ONNX-style image classifier: convolutions (dense, depthwise), pooling, resize, layer norm and an f32 head.</summary>
    internal static ComputeGraph VisionGraph()
    {
        var tg = new TG("android-vision");
        var x = tg.InF("image", 1, 3, 32, 32);
        Value Conv(Value input, int c, int o, int kernel, int stride, int groups)
        {
            var attrs = Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { kernel / 2, kernel / 2, kernel / 2, kernel / 2 }),
                ("dilations", new long[] { 1, 1 }), ("groups", (long)groups));
            var w = tg.RandW("w" + tg.Weights.Count, DataType.F32, 0.2f, o, c / groups, kernel, kernel);
            return tg.B.Unary("Relu", tg.B.Emit1("Conv", [input, w, tg.RandW("b" + tg.Weights.Count, DataType.F32, 0.1f, o)], attrs));
        }

        var y = Conv(x, 3, 32, 3, 2, 1);
        y = Conv(y, 32, 32, 3, 1, 32);
        y = Conv(y, 32, 64, 1, 1, 1);
        y = tg.B.Emit1("Pool", [y], Attributes.From(("mode", "max"), ("kernel", new long[] { 2, 2 }), ("strides", new long[] { 2, 2 }), ("pads", new long[] { 0, 0, 0, 0 })));
        y = tg.B.Emit1("Resize", [y], Attributes.From(("size", new long[] { 16, 16 }), ("mode", "nearest"), ("coord", "asymmetric"), ("nearest_mode", "floor")));
        y = Conv(y, 64, 64, 3, 2, 1);
        var tokens = tg.B.Reshape(tg.B.Permute(tg.B.Reshape(y, 64, 64), 1, 0), 64, 64);
        var normed = tg.B.Emit1("LayerNorm", [tokens, tg.RandW("lw", DataType.F32, 1f, 64), tg.RandW("lb", DataType.F32, 0.1f, 64)], Attributes.From(("eps", 1e-6f)));
        var logits = tg.B.MatMul(normed, tg.RandW("fc", DataType.F32, 0.05f, 100, 64));
        tg.B.Output("probabilities", tg.B.Emit1("Softmax", [logits]));
        return tg.B.Build();
    }

    /// <summary>What the profile checks need from a SPIR-V module: capabilities, workgroup size and workgroup-memory bytes.</summary>
    private sealed class SpirvModule
    {
        private const uint OpEntryPoint = 15, OpExecutionMode = 16, OpCapability = 17, OpTypeBool = 20, OpTypeInt = 21, OpTypeFloat = 22,
            OpTypeVector = 23, OpTypeMatrix = 24, OpTypeArray = 28, OpTypeStruct = 30, OpTypePointer = 32, OpConstant = 43, OpVariable = 59,
            OpExecutionModeId = 331;
        private const uint LocalSize = 17, LocalSizeId = 38, StorageWorkgroup = 4;

        public HashSet<uint> Capabilities { get; } = [];

        public long WorkgroupThreads { get; private set; }

        public long WorkgroupBytes { get; private set; }

        public string EntryName { get; private set; } = "";

        public static SpirvModule Read(ReadOnlySpan<byte> bytes)
        {
            var words = new uint[bytes.Length / 4];
            System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(bytes)[..words.Length].CopyTo(words);
            Assert.Equal(0x07230203u, words[0]);
            var module = new SpirvModule();
            var sizes = new Dictionary<uint, long>();
            var constants = new Dictionary<uint, long>();
            var pointers = new Dictionary<uint, (uint Storage, uint Type)>();
            uint[]? localSizeIds = null;
            for (int i = 5; i < words.Length;)
            {
                uint op = words[i] & 0xFFFF, count = words[i] >> 16;
                if (count == 0)
                {
                    break;
                }

                switch (op)
                {
                    case OpCapability:
                        module.Capabilities.Add(words[i + 1]);
                        break;
                    case OpEntryPoint:
                        module.EntryName = LiteralString(words, i + 3);
                        break;
                    case OpExecutionMode when words[i + 2] == LocalSize:
                        module.WorkgroupThreads = (long)words[i + 3] * words[i + 4] * words[i + 5];
                        break;
                    case OpExecutionModeId when words[i + 2] == LocalSizeId:
                        localSizeIds = [words[i + 3], words[i + 4], words[i + 5]];
                        break;
                    case OpTypeBool:
                        sizes[words[i + 1]] = 4;
                        break;
                    case OpTypeInt or OpTypeFloat:
                        sizes[words[i + 1]] = words[i + 2] / 8;
                        break;
                    case OpTypeVector or OpTypeMatrix:
                        sizes[words[i + 1]] = sizes.GetValueOrDefault(words[i + 2]) * words[i + 3];
                        break;
                    case OpTypeArray:
                        sizes[words[i + 1]] = sizes.GetValueOrDefault(words[i + 2]) * constants.GetValueOrDefault(words[i + 3]);
                        break;
                    case OpTypeStruct:
                        long total = 0;
                        for (int m = 2; m < count; m++)
                        {
                            total += sizes.GetValueOrDefault(words[i + m]);
                        }

                        sizes[words[i + 1]] = total;
                        break;
                    case OpTypePointer:
                        pointers[words[i + 1]] = (words[i + 2], words[i + 3]);
                        break;
                    case OpConstant:
                        constants[words[i + 2]] = words[i + 3];
                        break;
                    case OpVariable when words[i + 3] == StorageWorkgroup && pointers.TryGetValue(words[i + 1], out var pointer):
                        module.WorkgroupBytes += sizes.GetValueOrDefault(pointer.Type);
                        break;
                }

                i += (int)count;
            }

            if (localSizeIds is not null)
            {
                module.WorkgroupThreads = localSizeIds.Aggregate(1L, (a, id) => a * constants.GetValueOrDefault(id, 1));
            }

            return module;
        }

        private static string LiteralString(uint[] words, int at)
        {
            var text = new System.Text.StringBuilder();
            for (int i = at; i < words.Length; i++)
            {
                for (int b = 0; b < 4; b++)
                {
                    char c = (char)((words[i] >> (8 * b)) & 0xFF);
                    if (c == '\0')
                    {
                        return text.ToString();
                    }

                    text.Append(c);
                }
            }

            return text.ToString();
        }
    }
}
