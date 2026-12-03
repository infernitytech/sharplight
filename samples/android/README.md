# Android samples

- `Sharplight.AndroidSample`: .NET for Android app running mnist-12 (ONNX) on a drawn digit and SmolLM2-135M-Instruct on the CPU
  provider, with the CPU device's capabilities and tok/s. Build, models and self-test: [docs/android.md](../../docs/android.md) "Sample app".
  Needs the android workload, so it is not part of `Sharplight.slnx`.
  `-p:SharplightSampleVulkan=true` builds its Vulkan variant (Sharplight.Vulkan, optionally the opt-in kernel compiler package
  Sharplight.Native.KernelCompiler.Android with `-p:SharplightKernelCompilerVersion=<version>`; docs/android.md "Shipping the Android Slang").
