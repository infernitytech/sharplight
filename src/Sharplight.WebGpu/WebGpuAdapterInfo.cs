using Sharplight.WebGpu.Interop;

namespace Sharplight.WebGpu;

/// <summary>What the WebGPU implementation reports about the adapter a context runs on.</summary>
/// <param name="Vendor">Vendor name, e.g. <c>nvidia</c> (may be empty).</param>
/// <param name="Architecture">Architecture name (may be empty).</param>
/// <param name="Device">Device name (may be empty).</param>
/// <param name="Description">Driver / device description, e.g. <c>llvmpipe (LLVM 20.1.8, 256 bits)</c>.</param>
/// <param name="BackendType">The graphics API behind the adapter.</param>
/// <param name="AdapterType">Discrete, integrated, CPU or unknown.</param>
/// <param name="VendorId">PCI vendor id, or 0.</param>
/// <param name="DeviceId">PCI device id, or 0.</param>
/// <param name="SubgroupMinSize">Smallest subgroup (wave) size, or 0 when unknown.</param>
/// <param name="SubgroupMaxSize">Largest subgroup (wave) size, or 0 when unknown.</param>
internal sealed record WebGpuAdapterInfo(
    string Vendor,
    string Architecture,
    string Device,
    string Description,
    WgpuBackendType BackendType,
    WgpuAdapterType AdapterType,
    uint VendorId,
    uint DeviceId,
    uint SubgroupMinSize,
    uint SubgroupMaxSize);
