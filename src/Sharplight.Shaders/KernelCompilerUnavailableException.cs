namespace Sharplight.Shaders;

/// <summary>
/// A kernel was neither in the model's precompiled code nor in the artifact store, and this process has no kernel compiler (Slang's
/// native library is missing, as on Android, #798). The message names the kernel, the reason and how to precompile the model.
/// </summary>
/// <param name="message">What is missing and what to do.</param>
public sealed class KernelCompilerUnavailableException(string message) : Exception(message);
