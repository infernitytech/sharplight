using Sharplight.Runtime;

namespace Sharplight.Native;

/// <summary>
/// Passes <see cref="LoadProgress"/> to the host's progress callback, one call at a time; <see cref="Close"/> waits for a call in progress,
/// so none comes after the API function returned. Core's per-session <see cref="LoadStage.Ready"/> is not passed on: the API reports
/// its own once at the end (<see cref="Ready"/>). Thread-safe.
/// </summary>
internal sealed unsafe class ProgressSink(delegate* unmanaged[Cdecl]<void*, NativeProgress*, void> callback, void* userData) : IProgress<LoadProgress>
{
    private readonly delegate* unmanaged[Cdecl]<void*, NativeProgress*, void> _callback = callback;
    private readonly void* _userData = userData;
    private readonly Lock _lock = new();
    private bool _closed;

    public void Report(LoadProgress value)
    {
        if (PhaseOf(value.Stage) is { } phase)
        {
            Send(phase, value.Completed, value.Total, value.Cached, value.Detail);
        }
    }

    /// <summary>Reports <c>SHARPLIGHT_PHASE_READY</c>.</summary>
    public void Ready() => Send(Phase.Ready, 1, 1, 0, null);

    /// <summary>Ends the reports; returns when none is running.</summary>
    public void Close()
    {
        lock (_lock)
        {
            _closed = true;
        }
    }

    private void Send(int phase, long completed, long total, long cached, string? device)
    {
        if (_callback == null)
        {
            return;
        }

        lock (_lock)
        {
            if (_closed)
            {
                return;
            }

            byte* name = device is null ? null : Utf8.Allocate(device);
            var progress = new NativeProgress
            {
                StructSize = (uint)sizeof(NativeProgress),
                Phase = phase,
                Completed = (ulong)Math.Max(0, completed),
                Total = (ulong)Math.Max(0, total),
                Cached = (ulong)Math.Max(0, cached),
                Device = name,
            };
            NativeCallbacks.Enter();
            try
            {
                _callback(_userData, &progress);
            }
            finally
            {
                NativeCallbacks.Exit();
                System.Runtime.InteropServices.NativeMemory.Free(name);
            }
        }
    }

    private static int? PhaseOf(LoadStage stage) => stage switch
    {
        LoadStage.Reading => Phase.Reading,
        LoadStage.Building => Phase.Building,
        LoadStage.Placing => Phase.Placing,
        LoadStage.Compiling => Phase.Kernels,
        LoadStage.DeviceCompiling => Phase.DeviceStage,
        LoadStage.Uploading => Phase.Weights,
        _ => null,
    };

    /// <summary><c>sharplight_phase</c>.</summary>
    private static class Phase
    {
        public const int Reading = 1;
        public const int Building = 2;
        public const int Placing = 3;
        public const int Kernels = 4;
        public const int DeviceStage = 5;
        public const int Weights = 6;
        public const int Ready = 7;
    }
}
