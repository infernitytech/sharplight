namespace Sharplight.Shaders;

/// <summary>Code generation target for kernels.</summary>
internal enum ShaderTarget
{
    /// <summary>SPIR-V for Vulkan compute (pointers = physical storage buffers / BDA).</summary>
    SpirV,
    /// <summary>CUDA C++ source (compile with NVRTC).</summary>
    CudaSource,
    /// <summary>PTX assembly.</summary>
    Ptx,
    /// <summary>Metal Shading Language source.</summary>
    Metal,
    /// <summary>AMD GPU code object (the HIP provider: CUDA C++ compiled with hiprtc for one gfx architecture).</summary>
    HipCode,
    /// <summary>WGSL source for WebGPU (the WebGPU provider: kernels rewritten by <see cref="WgslSourceRewriter"/>, pointers emulated).</summary>
    Wgsl,
}
