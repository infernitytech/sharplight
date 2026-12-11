using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Models;

namespace Sharplight.Native;

/// <summary>The voice activity stream functions of <c>include/sharplight.h</c> (#2873).</summary>
internal static unsafe partial class Exports
{
    [UnmanagedCallersOnly(EntryPoint = "sharplight_vad_stream_create", CallConvs = [typeof(CallConvCdecl)])]
    public static int VadStreamCreate(nint model, uint sampleRate, nint* stream, byte** error)
    {
        return Guard(error, stream, "stream", () =>
        {
            if (sampleRate != 0 && sampleRate is < MinSampleRate or > MaxSampleRate)
            {
                throw NativeApiException.InvalidArgument($"sample_rate {sampleRate} is not between {MinSampleRate} and {MaxSampleRate} (0 = the detector's).");
            }

            OnModel(model, (e, m) =>
            {
                var created = new NativeVadStream(m);
                e.CreateVadStream(created, sampleRate == 0 ? null : (int)sampleRate, CancellationToken.None);
                var handle = NativeHandles.VadStreams.Add(created);
                e.TrackVadStream(handle);
                *stream = handle;
            });
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_vad_stream_get_info", CallConvs = [typeof(CallConvCdecl)])]
    public static int VadStreamGetInfo(nint stream, void* info, byte** error)
    {
        return Guard(error, () =>
        {
            if (info == null)
            {
                throw NativeApiException.InvalidArgument("info is NULL.");
            }

            uint size = *(uint*)info;
            if (size < (uint)sizeof(NativeVadStreamInfo))
            {
                throw NativeApiException.InvalidArgument($"info.struct_size {size} is smaller than sizeof(sharplight_vad_stream_info).");
            }

            *(NativeVadStreamInfo*)info = NativeHandles.VadStreams.Use(stream, s => s.Info);
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_vad_stream_frame_count", CallConvs = [typeof(CallConvCdecl)])]
    public static int VadStreamFrameCount(nint stream, nuint samples, nuint* count, byte** error)
    {
        return Guard(error, () =>
        {
            if (count == null)
            {
                throw NativeApiException.InvalidArgument("count is NULL.");
            }

            *count = 0;
            *count = (nuint)NativeHandles.VadStreams.Use(stream, s => s.GetFrameCount(CheckedSamples(samples)));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_vad_stream_push", CallConvs = [typeof(CallConvCdecl)])]
    public static int VadStreamPush(nint stream, float* samples, nuint count, float* probabilities, nuint capacity, nuint* written, byte** error)
    {
        return Guard(error, () =>
        {
            if (written == null)
            {
                throw NativeApiException.InvalidArgument("written is NULL.");
            }

            *written = 0;
            int length = CheckedSamples(count);
            if (samples == null && length != 0)
            {
                throw NativeApiException.InvalidArgument("samples is NULL.");
            }

            if (probabilities == null && capacity != 0)
            {
                throw NativeApiException.InvalidArgument("probabilities is NULL.");
            }

            int room = (int)Math.Min(capacity, int.MaxValue);
            NativeHandles.VadStreams.Use(stream, s => NativeHandles.Engines.Use(s.Engine, e =>
                *written = (nuint)e.OnTask<IVoiceActivityDetector, int>(s.Model, ModelKinds.VoiceActivity, CancellationToken.None,
                    (detector, token) => s.Push(detector, new ReadOnlySpan<float>(samples, length), new Span<float>(probabilities, room), token))));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_vad_stream_flush", CallConvs = [typeof(CallConvCdecl)])]
    public static int VadStreamFlush(nint stream, float* probabilities, nuint capacity, nuint* written, byte** error)
    {
        return Guard(error, () =>
        {
            if (written == null)
            {
                throw NativeApiException.InvalidArgument("written is NULL.");
            }

            *written = 0;
            if (probabilities == null && capacity != 0)
            {
                throw NativeApiException.InvalidArgument("probabilities is NULL.");
            }

            int room = (int)Math.Min(capacity, int.MaxValue);
            NativeHandles.VadStreams.Use(stream, s => NativeHandles.Engines.Use(s.Engine, e =>
                *written = (nuint)e.OnTask<IVoiceActivityDetector, int>(s.Model, ModelKinds.VoiceActivity, CancellationToken.None,
                    (detector, token) => s.Flush(detector, new Span<float>(probabilities, room), token))));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_vad_stream_reset", CallConvs = [typeof(CallConvCdecl)])]
    public static int VadStreamReset(nint stream, byte** error)
    {
        return Guard(error, () => NativeHandles.VadStreams.Use(stream, s => s.Reset()));
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_vad_stream_destroy", CallConvs = [typeof(CallConvCdecl)])]
    public static int VadStreamDestroy(nint stream, byte** error)
    {
        return Guard(error, () =>
        {
            if (stream == 0)
            {
                return;
            }

            var removed = NativeHandles.VadStreams.Remove(stream);
            NativeHandles.Engines.TryGet(removed.Engine)?.ForgetVadStream(stream);
            NativeEngine.DetachVadStream(removed);
        });
    }

    private static int CheckedSamples(nuint samples)
        => samples > int.MaxValue ? throw NativeApiException.InvalidArgument($"{samples} samples are more than one call takes ({int.MaxValue}).") : (int)samples;
}
