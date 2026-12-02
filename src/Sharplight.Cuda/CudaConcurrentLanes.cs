using Sharplight.Cuda.Interop;

namespace Sharplight.Cuda;

/// <summary>
/// Side streams of a graph capture (the device lends one set to one segment's capture at a time) that let a captured step graph run
/// independent launches side by side: <see cref="Fork"/> makes every lane wait for the work queued so far on the main stream, launches then
/// go to <see cref="Stream"/>, and <see cref="Join"/> makes the main stream wait for the lanes used since the fork. Inside a stream capture these event records and waits become the edges of the
/// graph, so the launches between a fork and its join are parallel branches of one graph node set. <see cref="Edge"/> events order single
/// launches on different lanes (a captured graph's edges between them).
/// </summary>
internal sealed unsafe class CudaConcurrentLanes : IDisposable
{
    /// <summary>Side streams; the batch's first launch stays on the main stream.</summary>
    public const int LaneCount = 3;

    // The side lanes, then the detached lane (DetachedStream).
    private readonly nint[] _streams = new nint[LaneCount + 1];
    private readonly nint[] _done = new nint[LaneCount + 1];
    private readonly bool[] _used = new bool[LaneCount + 1];
    /// <summary>Events marking launches that launches on other streams wait for (<see cref="Edge"/>), kept for the next captures.</summary>
    private readonly List<nint> _edges = [];
    private nint _fork;

    /// <summary>Creates the side streams and their events (the caller has the device's context current).</summary>
    /// <exception cref="CudaException">The driver could not create one (the ones created are destroyed).</exception>
    public CudaConcurrentLanes()
    {
        try
        {
            nint fork;
            CudaApi.Check(CudaApi.cuEventCreate(&fork, CudaApi.EventDisableTiming), "cuEventCreate");
            _fork = fork;
            for (int i = 0; i <= LaneCount; i++)
            {
                nint stream;
                nint done;
                CudaApi.Check(CudaApi.cuStreamCreate(&stream, CudaApi.StreamNonBlocking), "cuStreamCreate");
                _streams[i] = stream;
                CudaApi.Check(CudaApi.cuEventCreate(&done, CudaApi.EventDisableTiming), "cuEventCreate");
                _done[i] = done;
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Marks the point of <paramref name="main"/> the lanes start from (each lane waits for it when it is first used).</summary>
    public void Fork(nint main)
    {
        CudaApi.Check(CudaApi.cuEventRecord(_fork, main), "cuEventRecord");
        Array.Clear(_used);
    }

    /// <summary>The side stream for the <paramref name="index"/>-th side launch since the fork (round robin over the lanes).</summary>
    public nint Stream(int index)
    {
        int lane = index % LaneCount;
        if (!_used[lane])
        {
            CudaApi.Check(CudaApi.cuStreamWaitEvent(_streams[lane], _fork, 0), "cuStreamWaitEvent");
            _used[lane] = true;
        }

        return _streams[lane];
    }

    /// <summary>
    /// The stream of detached launches (<see cref="Sharplight.Shaders.Lowering.KernelLaunch.Detached"/>, #568): no other launch is put on it, so
    /// nothing queues behind a detached launch, and only <see cref="Join"/> at the end of the step waits for it. Each detached launch waits
    /// for the launch it starts after through an <see cref="Edge"/> event.
    /// </summary>
    public nint DetachedStream()
    {
        if (!_used[LaneCount])
        {
            CudaApi.Check(CudaApi.cuStreamWaitEvent(_streams[LaneCount], _fork, 0), "cuStreamWaitEvent");
            _used[LaneCount] = true;
        }

        return _streams[LaneCount];
    }

    /// <summary>Makes <paramref name="main"/> wait for every lane used since the fork (the detached lane included).</summary>
    public void Join(nint main)
    {
        for (int lane = 0; lane <= LaneCount; lane++)
        {
            if (_used[lane])
            {
                CudaApi.Check(CudaApi.cuEventRecord(_done[lane], _streams[lane]), "cuEventRecord");
                CudaApi.Check(CudaApi.cuStreamWaitEvent(main, _done[lane], 0), "cuStreamWaitEvent");
                _used[lane] = false;
            }
        }
    }

    /// <summary>
    /// Event <paramref name="slot"/> of the set that marks single launches for waits on other streams (graph edges between two lanes' launches);
    /// created on first use and kept with the lanes.
    /// </summary>
    public nint Edge(int slot)
    {
        while (_edges.Count <= slot)
        {
            nint created;
            CudaApi.Check(CudaApi.cuEventCreate(&created, CudaApi.EventDisableTiming), "cuEventCreate");
            _edges.Add(created);
        }

        return _edges[slot];
    }

    /// <inheritdoc />
    public void Dispose()
    {
        foreach (var edge in _edges)
        {
            CudaApi.cuEventDestroy(edge);
        }

        _edges.Clear();
        for (int i = 0; i <= LaneCount; i++)
        {
            if (_done[i] != 0)
            {
                CudaApi.cuEventDestroy(_done[i]);
                _done[i] = 0;
            }

            if (_streams[i] != 0)
            {
                CudaApi.cuStreamDestroy(_streams[i]);
                _streams[i] = 0;
            }
        }

        if (_fork != 0)
        {
            CudaApi.cuEventDestroy(_fork);
            _fork = 0;
        }
    }
}
