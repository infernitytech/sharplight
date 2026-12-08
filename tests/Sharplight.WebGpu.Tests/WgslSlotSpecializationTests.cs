namespace Sharplight.WebGpu.Tests;

/// <summary>
/// The WGSL passes that specialize a kernel for one launch (#2132): read-only slots, plain word access, constant pointer slots, unused slots (#2188) and folded grids, on WGSL
/// shaped like Slang's output for the pointer prelude (Kernels/wgsl_ptr.slang). Whether the results compile is checked by the kernel suite
/// on the WebGPU provider (<c>SHARPLIGHT_TEST_PROVIDER=webgpu</c>).
/// </summary>
public sealed class WgslSlotSpecializationTests
{
    private const string Kernel = """
        @binding(0) @group(0) var<storage, read> sl_params_Params_0_0 : array<u32>;
        @binding(1) @group(0) var<storage, read_write> sl_wg0_0 : array<atomic<u32>>;
        @binding(2) @group(0) var<storage, read_write> sl_wg1_0 : array<atomic<u32>>;
        fn sl_wg_load_0( b_1 : u32,  o_1 : u32) -> u32
        {
            var w_0 : u32 = (o_1 >> (u32(2)));
            var r_0 : u32;
            switch(b_1)
            {
            case u32(0):
                {
                    var _S3 : u32 = atomicLoad(&(sl_wg0_0[w_0]));
                    r_0 = _S3;
                }
            case u32(1):
                {
                    var _S4 : u32 = atomicLoad(&(sl_wg1_0[w_0]));
                    r_0 = _S4;
                }
            default :
                {
                    r_0 = u32(0);
                }
            }
            return r_0;
        }
        fn sl_wg_store_0( b_8 : u32,  o_8 : u32,  v_2 : u32)
        {
            var w_1 : u32 = (o_8 >> (u32(2)));
            switch(b_8)
            {
            case u32(0):
                {
                    atomicStore(&(sl_wg0_0[w_1]), v_2);
                }
            case u32(1):
                {
                    atomicStore(&(sl_wg1_0[w_1]), v_2);
                }
            default :
                {
                }
            }
            return;
        }
        @compute
        @workgroup_size(64, 1, 1)
        fn main(@builtin(workgroup_id) gid_0 : vec3<u32>, @builtin(local_invocation_id) ltid_0 : vec3<u32>)
        {
            var _S5 : u32 = sl_params_Params_0_0[(u32(0))/4];
            var _S6 : u32 = sl_params_Params_0_0[(u32(4))/4];
            var _S7 : u32 = sl_params_Params_0_0[(u32(8))/4];
            var _S8 : u32 = sl_params_Params_0_0[(u32(12))/4];
            var _S9 : u32 = sl_params_Params_0_0[(u32(16))/4];
            sl_wg_store_0(_S7, _S8 + gid_0.x * 4u, sl_wg_load_0(_S5, _S6 + gid_0.x * 4u) + _S9);
        }
        """;

    [Fact]
    public void ReadOnlySlotLoadsPlainlyAndDropsItsStores()
    {
        string wgsl = WgslSlotSpecialization.Apply(Kernel, 0b10, out uint applied);

        Assert.Equal(0b10u, applied);
        Assert.Contains("var<storage, read> sl_wg1_0 : array<u32>;", wgsl, StringComparison.Ordinal);
        Assert.Contains("var _S4 : u32 = sl_wg1_0[w_0];", wgsl, StringComparison.Ordinal);
        Assert.DoesNotContain("atomicStore(&(sl_wg1_0", wgsl, StringComparison.Ordinal);
        Assert.Contains("atomicStore(&(sl_wg0_0[w_1]), v_2);", wgsl, StringComparison.Ordinal);
        Assert.Contains("var<storage, read_write> sl_wg0_0 : array<atomic<u32>>;", wgsl, StringComparison.Ordinal);
    }

    [Fact]
    public void ReadOnlyValueOfAReadModifyWriteReadsZero()
    {
        string kernel = Kernel.Replace("atomicStore(&(sl_wg1_0[w_1]), v_2);", "var _S10 : u32 = atomicOr(&(sl_wg1_0[w_1]), v_2);", StringComparison.Ordinal);

        string wgsl = WgslSlotSpecialization.Apply(kernel, 0b10, out uint applied);

        Assert.Equal(0b10u, applied);
        Assert.Contains("var _S10 : u32 = u32(0);", wgsl, StringComparison.Ordinal);
    }

    [Fact]
    public void SlotWithAnUnknownUseStaysReadWrite()
    {
        string kernel = Kernel.Replace("atomicStore(&(sl_wg1_0[w_1]), v_2);",
            "var _S10 = atomicCompareExchangeWeak(&(sl_wg1_0[w_1]), 0u, v_2);", StringComparison.Ordinal);

        string wgsl = WgslSlotSpecialization.Apply(kernel, 0b10, out uint applied);

        Assert.Equal(0u, applied);
        Assert.Equal(kernel, wgsl);
    }

    [Fact]
    public void PlainAccessReplacesAtomicLoadsAndStores()
    {
        string wgsl = WgslSlotSpecialization.PlainAccess(Kernel, out bool applied);

        Assert.True(applied);
        Assert.DoesNotContain("atomic", wgsl, StringComparison.Ordinal);
        Assert.Contains("var<storage, read_write> sl_wg0_0 : array<u32>;", wgsl, StringComparison.Ordinal);
        Assert.Contains("var _S3 : u32 = sl_wg0_0[w_0];", wgsl, StringComparison.Ordinal);
        Assert.Contains("sl_wg1_0[w_1] = v_2;", wgsl, StringComparison.Ordinal);
    }

    [Fact]
    public void PlainAccessAfterReadOnlySlots()
    {
        string readOnly = WgslSlotSpecialization.Apply(Kernel, 0b01, out _);

        string wgsl = WgslSlotSpecialization.PlainAccess(readOnly, out bool applied);

        Assert.True(applied);
        Assert.Contains("var<storage, read> sl_wg0_0 : array<u32>;", wgsl, StringComparison.Ordinal);
        Assert.Contains("var<storage, read_write> sl_wg1_0 : array<u32>;", wgsl, StringComparison.Ordinal);
        Assert.DoesNotContain("atomic", wgsl, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("var _S10 : u32 = atomicOr(&(sl_wg0_0[w_1]), v_2);")]
    [InlineData("var _S10 : u32 = atomicAdd(&(sl_wg1_0[w_1]), v_2);")]
    public void KernelWithNarrowStoresOrAtomicsKeepsAtomicAccess(string statement)
    {
        string kernel = Kernel.Replace("atomicStore(&(sl_wg1_0[w_1]), v_2);", statement, StringComparison.Ordinal);

        string wgsl = WgslSlotSpecialization.PlainAccess(kernel, out bool applied);

        Assert.False(applied);
        Assert.Equal(kernel, wgsl);
    }

    [Fact]
    public void ConstantSlotsReplaceThePointerSlotWords()
    {
        string wgsl = WgslSlotSpecialization.ConstantSlots(Kernel, [1, 0]);

        Assert.Contains("var _S5 : u32 = u32(1);", wgsl, StringComparison.Ordinal);
        Assert.Contains("var _S7 : u32 = u32(0);", wgsl, StringComparison.Ordinal);
        // Offsets and scalars stay parameters.
        Assert.Contains("var _S6 : u32 = sl_params_Params_0_0[(u32(4))/4];", wgsl, StringComparison.Ordinal);
        Assert.Contains("var _S9 : u32 = sl_params_Params_0_0[(u32(16))/4];", wgsl, StringComparison.Ordinal);
    }

    [Fact]
    public void GridFoldRebuildsTheWorkgroupId()
    {
        string kernel = Kernel.Replace("@builtin(local_invocation_id) ltid_0 : vec3<u32>", "@builtin(global_invocation_id) dtid_0 : vec3<u32>", StringComparison.Ordinal);

        Assert.True(WgslGridFold.TryApply(kernel, out string wgsl));

        Assert.Contains("fn main(@builtin(workgroup_id) sl_fold_wg : vec3<u32>, @builtin(local_invocation_id) sl_fold_lid : vec3<u32>)", wgsl, StringComparison.Ordinal);
        Assert.Contains("let sl_fold_x : u32 = sl_params_Params_0_0[59u];", wgsl, StringComparison.Ordinal);
        Assert.Contains("let sl_fold_h : u32 = sl_params_Params_0_0[63u];", wgsl, StringComparison.Ordinal);
        Assert.Contains("let sl_fold_l : u32 = sl_fold_wg.x + sl_fold_w * (sl_fold_wg.y + sl_fold_h * sl_fold_wg.z);", wgsl, StringComparison.Ordinal);
        Assert.Contains("if (sl_fold_l >= sl_fold_x * sl_fold_y * sl_fold_z) { return; }", wgsl, StringComparison.Ordinal);
        Assert.Contains("let gid_0 : vec3<u32> = vec3<u32>(sl_fold_l % sl_fold_x, (sl_fold_l / sl_fold_x) % sl_fold_y, sl_fold_l / (sl_fold_x * sl_fold_y));", wgsl,
            StringComparison.Ordinal);
        Assert.Contains("let dtid_0 : vec3<u32> = gid_0 * vec3<u32>(64, 1, 1) + sl_fold_lid;", wgsl, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(75_968u, 1u, 1u, 37_984u, 2u, 1u)]
    [InlineData(131_071u, 1u, 1u, 43_691u, 3u, 1u)]
    [InlineData(75_968u, 2u, 1u, 50_646u, 3u, 1u)]
    [InlineData(64u, 100_000u, 1u, 65_307u, 98u, 1u)]
    [InlineData(1u, 1u, 70_000u, 35_000u, 2u, 1u)]
    [InlineData(65_535u, 32_768u, 2u, 65_535u, 32_768u, 2u)]
    public void GridFoldCoversTheGridWithinTheLimit(uint x, uint y, uint z, uint width, uint height, uint depth)
    {
        var split = WgslGridFold.Split(x, y, z, 65_535);

        Assert.Equal((width, height, depth), split);
        Assert.True((ulong)width * height * depth >= (ulong)x * y * z);
    }

    [Fact]
    public void GridFoldRefusesGridsBeyondThirtyTwoBits()
    {
        Assert.Null(WgslGridFold.Split(65_536, 65_536, 1, 65_535));
    }

    // Folding the linear workgroup index back gives every workgroup of the grid exactly once.
    [Theory]
    [InlineData(7u, 5u, 1u, 4u)]
    [InlineData(3u, 4u, 5u, 4u)]
    [InlineData(1u, 9u, 2u, 3u)]
    [InlineData(10u, 1u, 1u, 3u)]
    public void GridFoldVisitsEveryWorkgroupOnce(uint x, uint y, uint z, uint max)
    {
        var (w, h, d) = WgslGridFold.Split(x, y, z, max)!.Value;
        var seen = new HashSet<(uint, uint, uint)>();
        for (uint wz = 0; wz < d; wz++)
        {
            for (uint wy = 0; wy < h; wy++)
            {
                for (uint wx = 0; wx < w; wx++)
                {
                    uint l = wx + w * (wy + h * wz);
                    if (l < x * y * z)
                    {
                        Assert.True(seen.Add((l % x, l / x % y, l / (x * y))));
                    }
                }
            }
        }

        Assert.Equal((int)(x * y * z), seen.Count);
        Assert.True(w <= max && h <= max && d <= max);
    }

    [Fact]
    public void UnusedSlotsAreRemoved()
    {
        string wgsl = WgslSlotSpecialization.DropUnusedSlots(Kernel, 1, out bool applied);

        Assert.True(applied);
        Assert.DoesNotContain("sl_wg1_0", wgsl, StringComparison.Ordinal);
        Assert.DoesNotContain("case u32(1)", wgsl, StringComparison.Ordinal);
        Assert.Contains("var _S3 : u32 = atomicLoad(&(sl_wg0_0[w_0]));", wgsl, StringComparison.Ordinal);
        Assert.Contains("atomicStore(&(sl_wg0_0[w_1]), v_2);", wgsl, StringComparison.Ordinal);
        Assert.Contains("default :", wgsl, StringComparison.Ordinal);

        // The other passes still apply to what is left.
        Assert.True(WgslSlotSpecialization.PlainAccess(wgsl, out bool plain) is not null && plain);
    }

    [Fact]
    public void AllSlotsUsedLeavesTheKernel()
    {
        string wgsl = WgslSlotSpecialization.DropUnusedSlots(Kernel, 2, out bool applied);

        Assert.False(applied);
        Assert.Equal(Kernel, wgsl);
    }

    [Fact]
    public void SlotUsedOutsideItsSwitchCaseIsKept()
    {
        string kernel = Kernel.Replace("sl_wg_store_0(_S7,", "var _S10 : u32 = arrayLength(&sl_wg1_0);\n    sl_wg_store_0(_S7,", StringComparison.Ordinal);

        string wgsl = WgslSlotSpecialization.DropUnusedSlots(kernel, 1, out bool applied);

        Assert.False(applied);
        Assert.Equal(kernel, wgsl);
    }
}
