using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Runtime;
using Vortice.Vulkan;

namespace Sharplight.Vulkan;

/// <summary>Capabilities of one physical device.</summary>
internal sealed unsafe class PhysicalDeviceInfo
{
    public VkPhysicalDevice Handle { get; }
    public string Name { get; }
    public VkPhysicalDeviceType Type { get; }
    public uint VendorId { get; }
    public uint DriverVersion { get; }
    public VkVersion ApiVersion { get; }
    public HashSet<string> Extensions { get; } = [];
    public long DeviceLocalBytes { get; }
    /// <summary>Index of the largest device-local heap (the VRAM heap the budget is read from).</summary>
    public int DeviceLocalHeap { get; }
    /// <summary>
    /// The alignment of host memory imported through VK_EXT_external_memory_host (address and size), or 0 without the extension: the device
    /// then copies from mapped weight files only through staging memory.
    /// </summary>
    public long HostPointerAlignment { get; }

    /// <summary>VK_EXT_memory_budget is available.</summary>
    public bool MemoryBudgetExt { get; }
    /// <summary>Largest single memory allocation the driver accepts (maxMemoryAllocationSize).</summary>
    public ulong MaxMemoryAllocationSize { get; }
    /// <summary>Largest buffer the driver accepts (maxBufferSize of Vulkan 1.3; unlimited on older devices).</summary>
    public ulong MaxBufferSize { get; }
    /// <summary>Buffers can be bound to several memory allocations (sparseBinding), which splits buffers larger than one allocation.</summary>
    public bool SparseBinding { get; }
    /// <summary>Address space all sparse resources share (sparseAddressSpaceSize).</summary>
    public ulong SparseAddressSpaceSize { get; }
    /// <summary>
    /// VK_KHR_pipeline_binary with the pipelineBinaries feature (and VK_KHR_maintenance5, which it needs) is available: compiled
    /// pipelines can be exported and imported as individual binaries (<see cref="DeviceFeatures.KernelBinaries"/>).
    /// </summary>
    public bool PipelineBinaries { get; }
    /// <summary>The driver prefers its internal cache over application-managed pipeline binaries (pipelineBinaryPrefersInternalCache).</summary>
    public bool PrefersInternalPipelineCache { get; }
    /// <summary>
    /// The driver's internal pipeline cache can be turned off at device creation (pipelineBinaryInternalCacheControl), which the device
    /// does while its own device code persists the pipelines (#1324).
    /// </summary>
    public bool PipelineBinaryInternalCacheControl { get; }
    public uint SubgroupSize { get; }
    public uint MinSubgroupSize { get; }
    public uint MaxSubgroupSize { get; }
    public bool SubgroupSizeControl { get; }
    public bool ComputeFullSubgroups { get; }
    public uint MaxPushConstants { get; }
    /// <summary>Nanoseconds per timestamp tick.</summary>
    public float TimestampPeriod { get; }
    public uint MaxSharedMemory { get; }
    /// <summary>Most invocations of a workgroup along x (<c>maxComputeWorkGroupInvocations</c>, <c>maxComputeWorkGroupSize[0]</c>).</summary>
    public uint MaxWorkgroupThreads { get; }
    public uint[] MaxWorkgroupCount { get; }
    public bool CooperativeMatrix { get; }
    public bool CooperativeMatrix2 { get; }
    /// <summary>Supported subgroup-scope cooperative matrix configurations (VK_KHR_cooperative_matrix).</summary>
    public IReadOnlyList<CoopMatShape> CoopMatShapes { get; } = [];
    public bool ShaderFloat16 { get; }
    public bool ShaderBFloat16 { get; }
    public bool BFloat16CooperativeMatrix { get; }
    /// <summary>VK_EXT_shader_float8: 8-bit float types in shaders.</summary>
    public bool ShaderFloat8 { get; }
    /// <summary>VK_EXT_shader_float8: 8-bit float cooperative matrices.</summary>
    public bool Float8CooperativeMatrix { get; }
    /// <summary>Workgroup-scope (VK_NV_cooperative_matrix2 flexible-dimension) configurations, for diagnostics.</summary>
    public IReadOnlyList<string> CoopMat2Shapes { get; } = [];
    /// <summary>VK_NV_cooperative_vector matrix-vector type combinations, for diagnostics.</summary>
    public IReadOnlyList<string> CoopVecTypes { get; } = [];
    public bool IntegerDotProduct { get; }
    /// <summary>
    /// VK_KHR_portability_subset is reported (a layered implementation such as MoltenVK): the extension must be enabled, and
    /// the features in <see cref="PortabilityRestrictions"/> must not be used.
    /// </summary>
    public bool PortabilitySubset { get; }
    /// <summary>The driver is MoltenVK (VkPhysicalDeviceDriverProperties.driverID).</summary>
    public bool MoltenVK { get; }
    /// <summary>The VkPhysicalDevicePortabilitySubsetFeaturesKHR members the device does not support, for diagnostics.</summary>
    public IReadOnlyList<string> PortabilityRestrictions { get; } = [];
    /// <summary>Provider-neutral features (<see cref="DeviceFeatures"/>) this device supports.</summary>
    public IReadOnlySet<string> Features { get; }
    public bool VulkanMemoryModel { get; }
    /// <summary>Device scope in the Vulkan memory model (a feature of its own).</summary>
    public bool VulkanMemoryModelDeviceScope { get; }
    /// <summary>
    /// Whether workgroups of one dispatch can hand results to each other (<c>LoweringOptions.CrossWorkgroupFences</c>): the coherent
    /// accesses need device scope in the Vulkan memory model, and MoltenVK has no Metal equivalent to translate them to.
    /// </summary>
    public bool CrossWorkgroupFences => VulkanMemoryModel && VulkanMemoryModelDeviceScope && !PortabilitySubset && !Workarounds.Any(w => w.NoCrossWorkgroupFences);
    /// <summary>The driver (<c>VkPhysicalDeviceDriverProperties.driverID</c>).</summary>
    public VkDriverId DriverId { get; }
    /// <summary>The entries of <see cref="VulkanDriverWorkarounds"/> applied to this device (already folded into features and limits).</summary>
    public IReadOnlyList<VulkanDriverWorkaround> Workarounds { get; } = [];
    /// <summary>8-bit access to uniform buffers and push constants (optional: enabled only where supported).</summary>
    public bool UniformAndStorageBuffer8BitAccess { get; }
    /// <summary>16-bit access to uniform buffers and push constants (optional: enabled only where supported).</summary>
    public bool UniformAndStorageBuffer16BitAccess { get; }
    public List<string> MissingFeatures { get; } = [];
    public string? Uuid { get; }
    /// <summary>PCI device id (model) reported by the driver.</summary>
    public uint DeviceId { get; }
    /// <summary>
    /// VkPhysicalDeviceProperties.pipelineCacheUUID: identifies which driver pipeline caches this device accepts. Equal for every
    /// card of the same model on the same driver build, unlike <see cref="Uuid"/>, which identifies one physical card.
    /// </summary>
    public string PipelineCacheUuid { get; }
    /// <summary>
    /// Streaming multiprocessors / compute units (VK_NV_shader_sm_builtins, VK_AMD_shader_core_properties); 0 when the driver
    /// reports neither.
    /// </summary>
    public uint ComputeUnits { get; }
    /// <summary>Threads one compute unit keeps resident at most (warps per SM x 32, or wavefront slots x wave size); 0 when unknown.</summary>
    public uint ThreadsPerComputeUnit { get; }

    public PhysicalDeviceInfo(VulkanInstance inst, VkPhysicalDevice pd)
    {
        Handle = pd;
        var api = inst.Api;

        uint ec = 0;
        api.vkEnumerateDeviceExtensionProperties(pd, null, &ec, null);
        var eps = new VkExtensionProperties[ec];
        fixed (VkExtensionProperties* e = eps)
        {
            api.vkEnumerateDeviceExtensionProperties(pd, null, &ec, e);
        }

        foreach (var e in eps)
        {
            Extensions.Add(VulkanInstance.Name(e));
        }

        var sub = new VkPhysicalDeviceSubgroupProperties();
        var ssc = new VkPhysicalDeviceSubgroupSizeControlProperties { pNext = &sub };
        var maintenance3 = new VkPhysicalDeviceMaintenance3Properties { pNext = &ssc };
        // maintenance4 properties (maxBufferSize) may only be chained where Vulkan 1.3 or the extension provides them.
        VkPhysicalDeviceProperties basic;
        api.vkGetPhysicalDeviceProperties(pd, &basic);
        bool hasMaintenance4 = new VkVersion(basic.apiVersion) >= VkVersion.Version_1_3 || Extensions.Contains("VK_KHR_maintenance4");
        var maintenance4 = new VkPhysicalDeviceMaintenance4Properties { pNext = &maintenance3 };
        var idp = new VkPhysicalDeviceIDProperties { pNext = hasMaintenance4 ? &maintenance4 : &maintenance3 };
        var props2 = new VkPhysicalDeviceProperties2 { pNext = &idp };
        var smBuiltins = new VkPhysicalDeviceShaderSMBuiltinsPropertiesNV();
        var amdCores = new VkPhysicalDeviceShaderCorePropertiesAMD();
        var hostImport = new VkPhysicalDeviceExternalMemoryHostPropertiesEXT();
        if (Extensions.Contains("VK_EXT_external_memory_host"))
        {
            hostImport.pNext = props2.pNext;
            props2.pNext = &hostImport;
        }

        if (Extensions.Contains("VK_NV_shader_sm_builtins"))
        {
            smBuiltins.pNext = props2.pNext;
            props2.pNext = &smBuiltins;
        }

        if (Extensions.Contains("VK_AMD_shader_core_properties"))
        {
            amdCores.pNext = props2.pNext;
            props2.pNext = &amdCores;
        }

        api.vkGetPhysicalDeviceProperties2(pd, &props2);
        HostPointerAlignment = (long)hostImport.minImportedHostPointerAlignment;
        if (smBuiltins.shaderSMCount > 0)
        {
            ComputeUnits = smBuiltins.shaderSMCount;
            ThreadsPerComputeUnit = smBuiltins.shaderWarpsPerSM * 32;
        }
        else if (amdCores.shaderEngineCount > 0)
        {
            ComputeUnits = amdCores.shaderEngineCount * amdCores.shaderArraysPerEngineCount * amdCores.computeUnitsPerShaderArray;
            ThreadsPerComputeUnit = amdCores.simdPerComputeUnit * amdCores.wavefrontsPerSimd * amdCores.wavefrontSize;
        }
        var p = props2.properties;
        Name = Encoding.UTF8.GetString(MemoryMarshal.CreateReadOnlySpanFromNullTerminated(p.deviceName));
        Type = p.deviceType;
        VendorId = p.vendorID;
        DriverVersion = p.driverVersion;
        ApiVersion = new VkVersion(p.apiVersion);
        SubgroupSize = sub.subgroupSize;
        MinSubgroupSize = ssc.minSubgroupSize;
        MaxSubgroupSize = ssc.maxSubgroupSize;
        MaxPushConstants = p.limits.maxPushConstantsSize;
        MaxMemoryAllocationSize = maintenance3.maxMemoryAllocationSize > 0 ? maintenance3.maxMemoryAllocationSize : ulong.MaxValue;
        MaxBufferSize = hasMaintenance4 && maintenance4.maxBufferSize > 0 ? maintenance4.maxBufferSize : ulong.MaxValue;
        SparseAddressSpaceSize = p.limits.sparseAddressSpaceSize;
        TimestampPeriod = p.limits.timestampPeriod;
        MaxSharedMemory = p.limits.maxComputeSharedMemorySize;
        MaxWorkgroupThreads = Math.Min(p.limits.maxComputeWorkGroupInvocations, p.limits.maxComputeWorkGroupSize[0]);
        MaxWorkgroupCount = [p.limits.maxComputeWorkGroupCount[0], p.limits.maxComputeWorkGroupCount[1], p.limits.maxComputeWorkGroupCount[2]];
        Uuid = Convert.ToHexString(new ReadOnlySpan<byte>(idp.deviceUUID, 16));
        DeviceId = p.deviceID;
        PipelineCacheUuid = Convert.ToHexString(new ReadOnlySpan<byte>(p.pipelineCacheUUID, 16));

        // features
        var coop2 = new VkPhysicalDeviceCooperativeMatrix2FeaturesNV();
        var coop = new VkPhysicalDeviceCooperativeMatrixFeaturesKHR { pNext = Extensions.Contains("VK_NV_cooperative_matrix2") ? &coop2 : null };
        var f13 = new VkPhysicalDeviceVulkan13Features { pNext = Extensions.Contains("VK_KHR_cooperative_matrix") ? &coop : null };
        var f12 = new VkPhysicalDeviceVulkan12Features { pNext = &f13 };
        var f11 = new VkPhysicalDeviceVulkan11Features { pNext = &f12 };
        bool f8Extension = Extensions.Contains("VK_EXT_shader_float8");
        var f8 = new VkPhysicalDeviceShaderFloat8FeaturesEXT { pNext = &f11 };
        void* tail = f8Extension ? &f8 : &f11;
        bool bf16Extension = Extensions.Contains("VK_KHR_shader_bfloat16");
        var bf16 = new VkPhysicalDeviceShaderBfloat16FeaturesKHR { pNext = tail };
        var f2 = new VkPhysicalDeviceFeatures2 { pNext = bf16Extension ? &bf16 : tail };
        PortabilitySubset = Extensions.Contains("VK_KHR_portability_subset");
        var subset = new VkPhysicalDevicePortabilitySubsetFeaturesKHR { pNext = f2.pNext };
        if (PortabilitySubset)
        {
            f2.pNext = &subset;
        }

        api.vkGetPhysicalDeviceFeatures2(pd, &f2);
        SparseBinding = f2.features.sparseBinding;
        if (PortabilitySubset)
        {
            PortabilityRestrictions = UnsupportedPortabilityFeatures(subset);
        }

        // The Vulkan 1.3 features only count on a 1.3 device; a 1.2 device (e.g. an older MoltenVK) cannot enable them.
        bool vulkan13 = ApiVersion >= VkVersion.Version_1_3;
        SubgroupSizeControl = vulkan13 && f13.subgroupSizeControl;
        ComputeFullSubgroups = vulkan13 && f13.computeFullSubgroups;
        ShaderFloat16 = f12.shaderFloat16;
        VulkanMemoryModel = f12.vulkanMemoryModel;
        VulkanMemoryModelDeviceScope = f12.vulkanMemoryModelDeviceScope;
        UniformAndStorageBuffer8BitAccess = f12.uniformAndStorageBuffer8BitAccess;
        UniformAndStorageBuffer16BitAccess = f11.uniformAndStorageBuffer16BitAccess;
        CooperativeMatrix = coop.cooperativeMatrix;
        if (CooperativeMatrix)
        {
            uint cn = 0;
            api.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, &cn, null);
            var cps = new VkCooperativeMatrixPropertiesKHR[cn];
            for (int i = 0; i < cn; i++)
            {
                cps[i] = new VkCooperativeMatrixPropertiesKHR();
            }

            fixed (VkCooperativeMatrixPropertiesKHR* cp = cps)
            {
                api.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, &cn, cp);
            }

            CoopMatShapes = cps.Where(c => c.scope == VkScopeKHR.Subgroup)
                .Select(c => new CoopMatShape(c.MSize, c.NSize, c.KSize, c.AType.ToString(), c.BType.ToString(), c.CType.ToString(), c.ResultType.ToString()))
                .ToArray();
        }
        // VK_NV_cooperative_matrix2: workgroup-scope matrices with tensor-addressed / decoded loads. Our kernels use
        // 256-invocation workgroups with f16 inputs and f32 accumulation (the configuration llama.cpp also requires).
        if (CooperativeMatrix && Extensions.Contains("VK_NV_cooperative_matrix2") && coop2.cooperativeMatrixWorkgroupScope
            && coop2.cooperativeMatrixFlexibleDimensions && coop2.cooperativeMatrixTensorAddressing && coop2.cooperativeMatrixBlockLoads
            && coop2.cooperativeMatrixReductions && coop2.cooperativeMatrixConversions && coop2.cooperativeMatrixPerElementOperations)
        {
            uint fn = 0;
            api.vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV(pd, &fn, null);
            var fps = new VkCooperativeMatrixFlexibleDimensionsPropertiesNV[fn];
            for (int i = 0; i < fn; i++)
            {
                fps[i] = new VkCooperativeMatrixFlexibleDimensionsPropertiesNV();
            }

            fixed (VkCooperativeMatrixFlexibleDimensionsPropertiesNV* fp = fps)
            {
                api.vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV(pd, &fn, fp);
            }

            CoopMat2Shapes = fps.Select(f => $"{f.MGranularity}x{f.NGranularity}x{f.KGranularity}:{f.AType}*{f.BType}+{f.CType}->{f.ResultType}@{f.scope}/{f.workgroupInvocations}")
                .Distinct().ToArray();
            CooperativeMatrix2 = fps.Any(f => f.scope == VkScopeKHR.Workgroup && f.workgroupInvocations == 256
                && f.AType == VkComponentTypeKHR.Float16 && f.BType == VkComponentTypeKHR.Float16
                && f.CType == VkComponentTypeKHR.Float32 && f.ResultType == VkComponentTypeKHR.Float32
                && f.MGranularity <= 32 && f.NGranularity <= 32 && f.KGranularity <= 16);
        }
        ShaderBFloat16 = bf16Extension && bf16.shaderBFloat16Type;
        ShaderFloat8 = f8Extension && f8.shaderFloat8;
        Float8CooperativeMatrix = ShaderFloat8 && f8.shaderFloat8CooperativeMatrix;
        if (Extensions.Contains("VK_NV_cooperative_vector"))
        {
            uint vn = 0;
            api.vkGetPhysicalDeviceCooperativeVectorPropertiesNV(pd, &vn, null);
            var vps = new VkCooperativeVectorPropertiesNV[vn];
            for (int i = 0; i < vn; i++)
            {
                vps[i] = new VkCooperativeVectorPropertiesNV();
            }

            fixed (VkCooperativeVectorPropertiesNV* vp = vps)
            {
                api.vkGetPhysicalDeviceCooperativeVectorPropertiesNV(pd, &vn, vp);
            }

            CoopVecTypes = vps.Select(v => $"{v.inputType}/{v.inputInterpretation}*{v.matrixInterpretation}+{v.biasInterpretation}->{v.resultType}")
                .Distinct().ToArray();
        }
        BFloat16CooperativeMatrix = ShaderBFloat16 && bf16.shaderBFloat16CooperativeMatrix;
        IntegerDotProduct = vulkan13 && f13.shaderIntegerDotProduct;

        // Map Vulkan mechanisms onto provider-neutral feature names. A matrix feature is only reported
        // when the exact tile configuration our kernels use is supported.
        var feats = new HashSet<string> { DeviceFeatures.SubgroupOps };
        bool Shape(string s) => CoopMatShapes.Any(c => c.ToString() == s);
        if (ShaderFloat16)
        {
            feats.Add(DeviceFeatures.Float16);
        }

        if (ShaderBFloat16)
        {
            feats.Add(DeviceFeatures.BFloat16);
        }

        if (IntegerDotProduct)
        {
            feats.Add(DeviceFeatures.IntDot);
        }

        if (SubgroupSizeControl && ComputeFullSubgroups)
        {
            feats.Add(DeviceFeatures.SubgroupSizeControl);
        }

        if (CooperativeMatrix && ShaderFloat16 && Shape("16x16x16:f16*f16+f32->f32"))
        {
            feats.Add(DeviceFeatures.MatrixF16);
        }

        if (CooperativeMatrix && BFloat16CooperativeMatrix && Shape("16x16x16:bf16*bf16+f32->f32"))
        {
            feats.Add(DeviceFeatures.MatrixBF16);
        }

        if (CooperativeMatrix && Shape("16x16x32:i8*i8+i32->i32"))
        {
            feats.Add(DeviceFeatures.MatrixInt8);
        }

        if (ShaderFloat8)
        {
            feats.Add(DeviceFeatures.Float8);
        }

        if (CooperativeMatrix && Float8CooperativeMatrix && Shape("16x16x32:f8E4m3EXT*f8E4m3EXT+f32->f32"))
        {
            feats.Add(DeviceFeatures.MatrixFp8);
        }

        if (CooperativeMatrix2 && feats.Contains(DeviceFeatures.MatrixF16) && SubgroupSize == 32)
        {
            feats.Add(DeviceFeatures.MatrixWorkgroup);
        }

        // NVIDIA's cooperative matrices are its mma.sync fragments, whose element layout is fixed by the hardware.
        if (VendorId == 0x10DE && feats.Contains(DeviceFeatures.MatrixF16) && SubgroupSize == 32)
        {
            feats.Add(DeviceFeatures.MatrixMmaLayout);
        }

        // Vulkan does not report the architecture, so NVIDIA families go by PCI id: Ada (AD10x, 2680-28FF) and Blackwell (GB20x, from 2B80 on).
        bool ada = VendorId == 0x10DE && DeviceId is >= 0x2680 and <= 0x28FF && SubgroupSize == 32;
        bool blackwell = VendorId == 0x10DE && DeviceId is >= 0x2B80 and <= 0x2FFF && SubgroupSize == 32;

        // The transposed subgroup sums: checked bit for bit and timed on Blackwell (#510, benchmarks §283) and Ada (#616, benchmarks §377).
        if (ada || blackwell)
        {
            feats.Add(DeviceFeatures.SubgroupSumTree);
            // 16-byte-aligned matvec loads: Blackwell (#517, benchmarks §287) and Ada (#626, benchmarks §380).
            feats.Add(DeviceFeatures.AlignedVectorLoads);
        }

        if (blackwell)
        {
            // The FP8 skinny GEMM's aligned loads gain on Blackwell only (§287; 0.4-1.8 % slower on Ada, §380).
            feats.Add(DeviceFeatures.AlignedSkinnyLoads);
            // And the register split of 16-column chunked scan state plans (#556, benchmarks §308).
            feats.Add(DeviceFeatures.NarrowStateRegisterSplit);
        }

        Features = feats;

        void Need(bool ok, string what)
        {
            if (!ok)
            {
                MissingFeatures.Add(what);
            }
        }

        Need(ApiVersion >= VkVersion.Version_1_2, "Vulkan 1.2");
        Need(f12.bufferDeviceAddress, "bufferDeviceAddress");
        Need(f12.storageBuffer8BitAccess, "storageBuffer8BitAccess");
        Need(f12.shaderInt8, "shaderInt8");
        Need(f11.storageBuffer16BitAccess, "storageBuffer16BitAccess");
        Need(f2.features.shaderInt64, "shaderInt64");
        Need(f2.features.shaderInt16, "shaderInt16");
        Need((sub.supportedOperations & VkSubgroupFeatureFlags.Arithmetic) != 0, "subgroup arithmetic");
        Need((sub.supportedOperations & VkSubgroupFeatureFlags.Shuffle) != 0, "subgroup shuffle");
        Need(SubgroupSize >= 8, "subgroup size >= 8");
        Need(f12.scalarBlockLayout, "scalarBlockLayout");
        // Most kernels run 256-invocation workgroups (the Vulkan minimum guarantee is 128).
        Need(p.limits.maxComputeWorkGroupInvocations >= 256 && p.limits.maxComputeWorkGroupSize[0] >= 256, "256-invocation workgroups");

        var mp = new VkPhysicalDeviceMemoryProperties();
        api.vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        long local = 0;
        int heap = 0;
        for (int i = 0; i < mp.memoryHeapCount; i++)
        {
            if ((mp.memoryHeaps[i].flags & VkMemoryHeapFlags.DeviceLocal) != 0 && (long)mp.memoryHeaps[i].size > local)
            {
                local = (long)mp.memoryHeaps[i].size;
                heap = i;
            }
        }

        DeviceLocalBytes = local;
        DeviceLocalHeap = heap;
        MemoryBudgetExt = Extensions.Contains("VK_EXT_memory_budget");
        (PipelineBinaries, PrefersInternalPipelineCache, PipelineBinaryInternalCacheControl) = DetectPipelineBinaries(api, pd);
        var driver = new VkPhysicalDeviceDriverProperties();
        var driverProperties = new VkPhysicalDeviceProperties2 { pNext = &driver };
        api.vkGetPhysicalDeviceProperties2(pd, &driverProperties);
        MoltenVK = driver.driverID == VkDriverId.Moltenvk;
        DriverId = driver.driverID;
        Workarounds = VulkanDriverWorkarounds.For(VendorId, DriverId, DriverVersion, Name);
        if (Workarounds.Count > 0)
        {
            Features = VulkanDriverWorkarounds.Features(Features, Workarounds);
            MaxWorkgroupThreads = VulkanDriverWorkarounds.Limit(MaxWorkgroupThreads, Workarounds, w => w.MaxWorkgroupThreads);
            MaxSharedMemory = VulkanDriverWorkarounds.Limit(MaxSharedMemory, Workarounds, w => w.MaxSharedMemory);
        }
    }

    /// <summary>
    /// Whether VK_KHR_pipeline_binary is usable (extension, maintenance5 and the pipelineBinaries feature), whether the driver prefers its
    /// internal cache and whether that cache can be turned off.
    /// </summary>
    private (bool Supported, bool PrefersInternalCache, bool InternalCacheControl) DetectPipelineBinaries(VkInstanceApi api, VkPhysicalDevice pd)
    {
        bool maintenance5 = ApiVersion >= VkVersion.Version_1_4 || Extensions.Contains("VK_KHR_maintenance5");
        if (!Extensions.Contains("VK_KHR_pipeline_binary") || !maintenance5)
        {
            return (false, false, false);
        }

        var binaryFeatures = new VkPhysicalDevicePipelineBinaryFeaturesKHR();
        var maintenance5Features = new VkPhysicalDeviceMaintenance5Features { pNext = &binaryFeatures };
        var features = new VkPhysicalDeviceFeatures2 { pNext = &maintenance5Features };
        api.vkGetPhysicalDeviceFeatures2(pd, &features);
        var binaryProperties = new VkPhysicalDevicePipelineBinaryPropertiesKHR();
        var properties = new VkPhysicalDeviceProperties2 { pNext = &binaryProperties };
        api.vkGetPhysicalDeviceProperties2(pd, &properties);
        return (binaryFeatures.pipelineBinaries && maintenance5Features.maintenance5, binaryProperties.pipelineBinaryPrefersInternalCache,
            binaryProperties.pipelineBinaryInternalCacheControl);
    }

    /// <summary>
    /// Names of the portability-subset features the device lacks. The compute kernels use none of them (no events, image
    /// views, samplers or graphics state), so they only matter for diagnostics.
    /// </summary>
    private static string[] UnsupportedPortabilityFeatures(VkPhysicalDevicePortabilitySubsetFeaturesKHR f)
    {
        var missing = new List<string>();
        void Check(bool supported, string name)
        {
            if (!supported)
            {
                missing.Add(name);
            }
        }

        Check(f.constantAlphaColorBlendFactors, "constantAlphaColorBlendFactors");
        Check(f.events, "events");
        Check(f.imageViewFormatReinterpretation, "imageViewFormatReinterpretation");
        Check(f.imageViewFormatSwizzle, "imageViewFormatSwizzle");
        Check(f.imageView2DOn3DImage, "imageView2DOn3DImage");
        Check(f.multisampleArrayImage, "multisampleArrayImage");
        Check(f.mutableComparisonSamplers, "mutableComparisonSamplers");
        Check(f.pointPolygons, "pointPolygons");
        Check(f.samplerMipLodBias, "samplerMipLodBias");
        Check(f.separateStencilMaskRef, "separateStencilMaskRef");
        Check(f.shaderSampleRateInterpolationFunctions, "shaderSampleRateInterpolationFunctions");
        Check(f.tessellationIsolines, "tessellationIsolines");
        Check(f.tessellationPointMode, "tessellationPointMode");
        Check(f.triangleFans, "triangleFans");
        Check(f.vertexAttributeAccessBeyondStride, "vertexAttributeAccessBeyondStride");
        return [.. missing];
    }

    /// <summary><see cref="DeviceInfo.ConcurrentWorkgroups"/> of integrated GPUs and CPU implementations whose driver reports no compute units.</summary>
    private const int SmallDeviceWorkgroups = 64;

    /// <summary>
    /// <see cref="DeviceInfo.ConcurrentWorkgroups"/>: from <see cref="ComputeUnits"/> and <see cref="ThreadsPerComputeUnit"/> where the
    /// driver reports them (VK_NV_shader_sm_builtins, VK_AMD_shader_core_properties), else 64 on integrated GPUs and CPU
    /// implementations (a few dozen workgroups at once) and 0 (sized for a large GPU) on the others.
    /// </summary>
    private int ConcurrentWorkgroups()
    {
        int derived = DeviceInfo.ConcurrentWorkgroupsOf(ComputeUnits, ThreadsPerComputeUnit);
        if (derived > 0)
        {
            return derived;
        }

        return Type is VkPhysicalDeviceType.IntegratedGpu or VkPhysicalDeviceType.Cpu ? SmallDeviceWorkgroups : 0;
    }

    /// <summary><see cref="DeviceInfo.PrefersGraphFrontEnds"/> of a device of type <paramref name="type"/>: discrete GPUs only.</summary>
    internal static bool PrefersGraphFrontEndsOf(VkPhysicalDeviceType type) => type == VkPhysicalDeviceType.DiscreteGpu;

    public DeviceInfo ToDeviceInfo(int index) => new()
    {
        Provider = VulkanProvider.ProviderName,
        Index = index,
        Name = Name,
        Kind = Type switch
        {
            VkPhysicalDeviceType.DiscreteGpu => DeviceKind.DiscreteGpu,
            VkPhysicalDeviceType.IntegratedGpu => DeviceKind.IntegratedGpu,
            VkPhysicalDeviceType.VirtualGpu => DeviceKind.VirtualGpu,
            VkPhysicalDeviceType.Cpu => DeviceKind.Cpu,
            _ => DeviceKind.Other,
        },
        TotalMemory = DeviceLocalBytes,
        Vendor = VendorId switch { 0x10DE => "NVIDIA", 0x1002 => "AMD", 0x8086 => "Intel", 0x13B5 => "ARM", 0x5143 => "Qualcomm", 0x144D => "Samsung", 0x1010 => "Imagination", 0x106B => "Apple", _ => $"0x{VendorId:X4}" },
        Driver = DriverVersion.ToString(),
        Uuid = Uuid,
        Features = Features,
        // Display-driving / host-memory-sharing GPUs get a watchdog-friendly submission size; discrete GPUs run flat out.
        SubmissionBudgetMs = Type == VkPhysicalDeviceType.IntegratedGpu ? 250 : 0,
        // #1546 (benchmarks/1546.md): graph front ends are 1.4-3.4x faster than the host on a discrete GPU (RTX 4090, FFT Dft); integrated and
        // virtual GPUs stay on the host (a 2-CU Radeon iGPU was at the host's speed, llvmpipe is the CPU; §301.5).
        PrefersGraphFrontEnds = PrefersGraphFrontEndsOf(Type),
        ConcurrentWorkgroups = ConcurrentWorkgroups(),
        Capabilities = Describe(),
    };

    /// <summary>Driver-specific properties for diagnostics (<see cref="DeviceInfo.Capabilities"/>).</summary>
    private Dictionary<string, string> Describe()
    {
        var capabilities = new Dictionary<string, string>
        {
            ["api_version"] = ApiVersion.ToString(),
            ["subgroup_size"] = SubgroupSize.ToString(),
            ["subgroup_size_range"] = $"{MinSubgroupSize}-{MaxSubgroupSize}",
            ["fp16"] = ShaderFloat16.ToString(),
            ["bf16"] = ShaderBFloat16.ToString(),
            ["fp8"] = ShaderFloat8.ToString(),
            ["cooperative_matrix"] = CooperativeMatrix.ToString(),
            ["cooperative_matrix2_nv"] = CooperativeMatrix2.ToString(),
            ["coopmat_shapes"] = string.Join(" ", CoopMatShapes.Select(c => c.ToString())),
            ["coopmat2_shapes"] = string.Join(" ", CoopMat2Shapes),
            ["coopvec_types"] = string.Join(" ", CoopVecTypes),
            ["integer_dot_product"] = IntegerDotProduct.ToString(),
            ["max_shared_memory"] = MaxSharedMemory.ToString(),
            ["max_workgroup_threads"] = MaxWorkgroupThreads.ToString(),
            ["compute_units"] = ComputeUnits.ToString(),
            ["cross_workgroup_fences"] = CrossWorkgroupFences.ToString(),
            ["threads_per_compute_unit"] = ThreadsPerComputeUnit.ToString(),
            ["max_push_constants"] = MaxPushConstants.ToString(),
            ["memory_budget"] = MemoryBudgetExt.ToString(),
            ["host_pointer_alignment"] = HostPointerAlignment.ToString(),
            ["max_memory_allocation"] = MaxMemoryAllocationSize.ToString(),
            ["max_buffer_size"] = MaxBufferSize.ToString(),
            ["sparse_binding"] = SparseBinding.ToString(),
            ["kernel_binaries"] = PipelineBinaries.ToString(),
            ["driver_id"] = DriverId.ToString(),
        };
        if (Workarounds.Count > 0)
        {
            capabilities["driver_workarounds"] = string.Join(" ", Workarounds.Select(w => w.Id));
        }

        if (PortabilitySubset)
        {
            capabilities["portability_subset"] = "True";
            capabilities["portability_restrictions"] = string.Join(" ", PortabilityRestrictions);
        }

        return capabilities;
    }
}
