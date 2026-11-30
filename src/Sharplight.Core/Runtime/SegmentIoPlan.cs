using Sharplight.Graph;

namespace Sharplight.Runtime;

/// <summary>
/// Where the values that cross the segments of one compiled graph live in the memory its segments on one device share (one instance per
/// device slot, <see cref="CompileOptions.SegmentIo"/>). The segments run in order, so a value needs its memory only from the segment that
/// produces it (or the host sets it for) to the last one of the device that reads it, and a value that a segment leaves to a later segment
/// of the device needs one buffer rather than an output and an input buffer. Graph inputs, which the host sets once for all segments, and
/// graph outputs, which it reads after the run, keep buffers of their own.
/// </summary>
public sealed class SegmentIoPlan
{
    private readonly Dictionary<(int Segment, Value Value), (long Offset, long Bytes)> _ranges = [];
    private readonly HashSet<(int Segment, Value Value)> _hostInputs = [];

    private SegmentIoPlan(int deviceSlot)
    {
        DeviceSlot = deviceSlot;
    }

    /// <summary><c>SHARPLIGHT_SHARED_SEGMENT_IO=0</c>: every segment keeps input and output buffers of its own (for comparison).</summary>
    private static readonly bool s_enabled = Environment.GetEnvironmentVariable("SHARPLIGHT_SHARED_SEGMENT_IO") is not ("0" or "false");

    /// <summary>Copies of the shared memory a device holds (<see cref="IComputeDevice.SharedSegmentIoCopies"/>), 0 when it shares none.</summary>
    internal static int CopiesOn(IComputeDevice device) => s_enabled ? device.SharedSegmentIoCopies : 0;

    /// <summary>The device slot of the placement whose segments share the memory.</summary>
    public int DeviceSlot { get; }

    /// <summary>Size of the shared memory.</summary>
    public long Bytes { get; private set; }

    /// <summary>Where segment <paramref name="segment"/> finds <paramref name="value"/>, an input or output of it.</summary>
    /// <param name="segment">The segment's index.</param>
    /// <param name="value">The value.</param>
    /// <param name="offset">Offset in the shared memory.</param>
    /// <param name="bytes">The value's bytes at the compile bounds.</param>
    /// <returns>False when the value has a buffer of its own in this segment.</returns>
    public bool TryGetRange(int segment, Value value, out long offset, out long bytes)
    {
        bool found = _ranges.TryGetValue((segment, value), out var range);
        (offset, bytes) = range;
        return found;
    }

    /// <summary>
    /// Whether the host sets <paramref name="value"/> for segment <paramref name="segment"/>: another device's segment produced it.
    /// </summary>
    public bool IsHostInput(int segment, Value value) => _hostInputs.Contains((segment, value));

    /// <summary>The plan of the segments of <paramref name="plan"/> on slot <paramref name="deviceSlot"/> at the bounds of <paramref name="compile"/>; null when they share nothing.</summary>
    internal static SegmentIoPlan? Create(ComputeGraph graph, PlacementPlan plan, int deviceSlot, CompileOptions compile)
    {
        var io = new SegmentIoPlan(deviceSlot);
        var graphOutputs = graph.Outputs.Values.ToHashSet();
        var items = new List<(long Bytes, int First, int Last)>();
        var users = new List<(Value Value, List<int> Segments)>();
        var produced = new Dictionary<Value, int>();
        for (int i = 0; i < plan.Segments.Count; i++)
        {
            var segment = plan.Segments[i];
            if (segment.DeviceSlot != deviceSlot || segment.Nodes is [{ Op.Category: OpCategory.ControlFlow }])
            {
                continue;
            }

            foreach (var v in segment.Inputs)
            {
                if (v.Kind != ValueKind.Intermediate || graphOutputs.Contains(v) || v.Type.Kind == Tensors.DataTypeKind.String)
                {
                    continue;
                }

                if (produced.TryGetValue(v, out int item))
                {
                    items[item] = items[item] with { Last = i };
                    users[item].Segments.Add(i);
                    continue;
                }

                // The host sets it before each segment that reads it.
                items.Add((PlacementPlanner.ValueBytes(v, compile), i, i));
                users.Add((v, [i]));
                io._hostInputs.Add((i, v));
            }

            foreach (var v in segment.Outputs)
            {
                if (!graphOutputs.Contains(v) && v.Type.Kind != Tensors.DataTypeKind.String)
                {
                    produced[v] = items.Count;
                    items.Add((PlacementPlanner.ValueBytes(v, compile), i, i));
                    users.Add((v, [i]));
                }
            }
        }

        if (users.SelectMany(u => u.Segments).Distinct().Count() < 2)
        {
            return null;
        }

        var (offsets, bytes) = SegmentIoPacker.Pack(items);
        io.Bytes = bytes;
        for (int i = 0; i < items.Count; i++)
        {
            foreach (int segment in users[i].Segments)
            {
                io._ranges[(segment, users[i].Value)] = (offsets[i], items[i].Bytes);
            }
        }

        return io;
    }
}
