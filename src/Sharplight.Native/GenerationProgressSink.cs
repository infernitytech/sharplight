using Sharplight.Vision;

namespace Sharplight.Native;

/// <summary>
/// Calls the host's <c>sharplight_generation_callback</c> (#1488) on the thread that runs the generation: one report, with its previews in a
/// temporary allocation that lives for the call.
/// </summary>
internal sealed unsafe class GenerationProgressSink(delegate* unmanaged[Cdecl]<void*, NativeGenerationProgress*, void> callback, void* userData)
{
    /// <summary><c>SHARPLIGHT_GENERATION_*</c>.</summary>
    public const int Denoising = 0;
    public const int Conditioning = 1;
    public const int Decoding = 2;
    public const int Encoding = 3;
    public const int Restoring = 4;
    public const int Working = 5;

    private readonly delegate* unmanaged[Cdecl]<void*, NativeGenerationProgress*, void> _callback = callback;
    private readonly void* _userData = userData;

    /// <summary>Whether the host gave a callback.</summary>
    public bool Active => _callback != null;

    /// <summary>Reports <paramref name="step"/> of <paramref name="total"/> steps of a phase, with the previews (may be null or empty).</summary>
    public void Report(int phase, int step, int total, IReadOnlyList<RgbImage>? previews)
        => Send(phase, step, total, total > 0 ? Math.Clamp((double)step / total, 0, 1) : 0, previews);

    /// <summary>Reports a fraction without steps (<see cref="Working"/>).</summary>
    public void Report(double fraction) => Send(Working, 0, 0, double.IsFinite(fraction) ? Math.Clamp(fraction, 0, 1) : 0, null);

    private void Send(int phase, int step, int total, double fraction, IReadOnlyList<RgbImage>? previews)
    {
        if (_callback == null)
        {
            return;
        }

        int count = previews?.Count ?? 0;
        byte* memory = null;
        NativeImage* images = null;
        if (previews is { Count: > 0 })
        {
            var block = new NativeBlock();
            int entries = block.Reserve<NativeImage>(count);
            var pixels = previews.Select(image => NativeImages.Reserve(block, image)).ToArray();
            memory = block.Allocate();
            images = block.At<NativeImage>(entries);
            for (int i = 0; i < count; i++)
            {
                images[i] = NativeImages.Put(block, pixels[i], previews[i]);
            }
        }

        try
        {
            var progress = new NativeGenerationProgress
            {
                StructSize = (uint)sizeof(NativeGenerationProgress),
                Phase = phase,
                Step = step,
                TotalSteps = total,
                Fraction = fraction,
                PreviewCount = (nuint)count,
                PreviewSize = (uint)sizeof(NativeImage),
                Previews = images,
            };
            NativeCallbacks.Enter();
            try
            {
                _callback(_userData, &progress);
            }
            finally
            {
                NativeCallbacks.Exit();
            }
        }
        finally
        {
            System.Runtime.InteropServices.NativeMemory.Free(memory);
        }
    }
}
