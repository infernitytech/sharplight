namespace Sharplight.Native;

/// <summary>
/// The pool the C API's own per-call buffers come from (#1518, docs/api/buffers.md): copies of the recordings one-shot calls read (returned when
/// the call has written its result). The C API has no pool setting; tests swap in a counting pool.
/// </summary>
internal static class NativeBuffers
{
    /// <summary>The pool; <see cref="BufferPool.Shared"/>.</summary>
    public static BufferPool Pool { get; set; } = BufferPool.Shared;
}
