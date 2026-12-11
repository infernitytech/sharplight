using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Runtime;

/// <summary>
/// Pipeline-style partitioner. Placement groups (normally one per layer) are assigned to devices in
/// graph order, filling each device up to its share of the total memory. Groups that fit nowhere
/// go to the fallback device (CPU offload); so do individual nodes the chosen device can't run.
/// With a fallback device, the gathers of a lookup table (a weight that only <c>Gather</c> reads: token embeddings, n-gram tables)
/// form a placement group of their own (<see cref="TableGroupSuffix"/>), and a table that does not fit the current device goes to the
/// fallback without taking the following layers with it.
/// With a fallback device, the routed experts of a mixture-of-experts layer (the expert-indexed products whose weight bank holds more
/// experts than a token selects, with the activations between them) also form a group of their own (<see cref="ExpertGroupSuffix"/>).
/// When the model does not fit the devices, the routed experts of the first layers go to the fallback, as few layers as needed, and
/// everything else (attention, shared experts, dense layers, the output head) stays on the devices: a token reads its few selected
/// experts but every row of the dense weights, so the fallback reads the fewest bytes per token
/// (<see cref="PlacementOptions.SplitExperts"/>).
/// </summary>
public static class PlacementPlanner
{
    /// <summary>Suffix of the placement group that holds the gathers of a lookup table, appended to the group of the gathers.</summary>
    public const string TableGroupSuffix = "#table";

    /// <summary>Suffix of the placement group that holds a layer's routed experts, appended to the layer's group.</summary>
    public const string ExpertGroupSuffix = "#experts";

    /// <summary>
    /// Distributes a graph over devices and cuts it into segments.
    /// </summary>
    /// <param name="graph">The graph to place.</param>
    /// <param name="options">Devices, fallback and memory reserve.</param>
    /// <exception cref="ArgumentException">No device was given.</exception>
    /// <exception cref="InsufficientMemoryException">A placement group fits on no device and no fallback device is configured.</exception>
    /// <exception cref="NotSupportedException">A node is supported neither by its device nor by the fallback device.</exception>
    public static PlacementPlan Plan(ComputeGraph graph, PlacementOptions options)
    {
        var slots = options.Devices.ToList();
        int fallbackSlot = -1;
        if (options.Fallback is not null)
        {
            slots.Add(options.Fallback);
            fallbackSlot = slots.Count - 1;
        }

        if (slots.Count == 0)
        {
            throw new ArgumentException("No devices given.");
        }

        bool splitExperts = fallbackSlot >= 0 && (ProcessOverrides.SplitExperts ?? options.SplitExperts);
        var groupOf = GroupKeys(graph, fallbackSlot >= 0, splitExperts);
        var (groupOrder, groupBytes, mappedBytes, deviceBytes) = MeasureGroups(graph, options.Compile, groupOf, ResidentWeightBytes(graph, options.Devices.Select(d => d.Device), options.Compile));
        var transfers = splitExperts ? MeasureExpertTransfers(graph, options.Compile, groupOf) : [];
        bool stream = splitExperts && options.StreamExpertsMinRows > 0 && slots[fallbackSlot].Device.Info.Kind == DeviceKind.Cpu
            && options.Devices.Any(d => d.Device.StreamsWeights);
        var sparseBytes = stream && CompiledModel.SparseExpertRows > 0 && options.Devices.Any(d => d.Device.StreamsSelectedExperts)
            ? SparseExpertBytes(graph, groupOf, CompiledModel.SparseExpertRows) : [];
        var estimator = new SegmentMemoryEstimator(graph, options, groupOf);
        var groupDevice = AssignGroups(groupOrder, groupBytes, deviceBytes, mappedBytes, transfers, estimator, stream, sparseBytes, options, slots.Count, fallbackSlot, out long[] used, out long overhead);
        var diskGroups = DiskExpertGroups(groupDevice, groupBytes, mappedBytes, transfers, options, fallbackSlot, splitExperts, used);
        // GPUs that stream from the expert cache's slots run the disk layers' large passes too: the placement made for streaming stands.
        bool diskStream = diskGroups.Count > 0 && stream && options.Compile.DiskExperts is { PrefillsOnDevices: true }
            && options.Devices.All(d => d.Device.StreamsFromExpertCache);
        if (diskGroups.Count > 0 && (stream || sparseBytes.Count > 0) && !diskStream)
        {
            // Elsewhere experts read from disk run on the CPU for every pass (no streamed prefill of the mapped file): place again without the
            // GPU memory the streaming and the sparse banks keep free, so more expert layers stay on the devices.
            stream = false;
            sparseBytes = [];
            groupDevice = AssignGroups(groupOrder, groupBytes, deviceBytes, mappedBytes, transfers, estimator, stream, sparseBytes, options, slots.Count, fallbackSlot, out used, out overhead);
            diskGroups = [.. groupDevice.Where(kv => kv.Value == fallbackSlot && IsExpertGroup(kv.Key)).Select(kv => kv.Key)];
        }

        RegisterDiskExperts(graph, options.Compile.DiskExperts, diskGroups, groupOf);
        var prediction = PredictionNodes(graph);
        var nodeSlot = AssignNodes(graph, slots, groupDevice, fallbackSlot, groupOf, prediction);
        var segments = BuildSegments(graph, nodeSlot, slots, options.GroupDataDependentCounts, prediction);
        return new PlacementPlan
        {
            Slots = slots,
            Segments = segments,
            GroupDevice = groupDevice,
            BytesPerSlot = Enumerable.Range(0, slots.Count).ToDictionary(i => i, i => used[i]),
            PagedBytesPerSlot = PagedBytes(groupDevice, groupBytes, mappedBytes, diskGroups, options),
            HeadroomPerSlot = Headroom(options, used, overhead, out var available),
            AvailablePerSlot = available,
            StreamedSegments = stream ? StreamedSegments(segments, slots, fallbackSlot, groupOf, prediction) : new Dictionary<int, int>(),
            DiskExpertGroups = diskGroups,
        };
    }

    /// <summary>
    /// Per pipeline slot whose device holds copies of its weights (not memory-mapped in place): the bytes of its capacity (its memory limit or
    /// available memory, less the reserve) the placement left unused beside the weights, state and the estimated overhead of the groups moved to
    /// the fallback (<see cref="PlacementPlan.HeadroomPerSlot"/>), and in <paramref name="available"/> the devices' available memory.
    /// </summary>
    private static Dictionary<int, long> Headroom(PlacementOptions options, long[] used, long overhead, out Dictionary<int, long> available)
    {
        var headroom = new Dictionary<int, long>();
        available = [];
        for (int i = 0; i < options.Devices.Count; i++)
        {
            var d = options.Devices[i];
            if (d.MemoryLimit is null && d.Device.UsesMappedWeightsInPlace)
            {
                continue;
            }

            available[i] = d.Device.AvailableMemory;
            headroom[i] = Math.Max(0, (d.MemoryLimit ?? available[i]) - options.DeviceReserveBytes - overhead - used[i]);
        }

        return headroom;
    }

    /// <summary>Registers the expert weights of the expert products in <paramref name="diskGroups"/> with the store (their CPU segments then read them from disk).</summary>
    private static void RegisterDiskExperts(ComputeGraph graph, Experts.ExpertStore? store, HashSet<string> diskGroups, Func<Node, string> groupOf)
    {
        if (store is null || diskGroups.Count == 0)
        {
            return;
        }

        foreach (var n in graph.Nodes)
        {
            if (n.Op.Name == "MatMulId" && n.Inputs[1].Weight is { } w && diskGroups.Contains(groupOf(n)))
            {
                int slotsPerRow = n.Inputs[2].Shape is { Rank: 2 } ids && !ids[1].IsSymbolic ? (int)ids[1].Fixed : 1;
                store.TryRegister(w, groupOf(n), slotsPerRow);
            }
        }
    }

    /// <summary>
    /// The routed-expert groups on a CPU fallback that stay on disk (<see cref="CompileOptions.DiskExperts"/>): all of them when the store
    /// decides that they do not fit host memory beside the CPU's other weights and state (or the cache asked for is smaller), else none.
    /// Lookup tables the CPU reads from the mapped file do not count: a token gathers a few rows of them, and the pages it touched are
    /// reclaimable (a 27 GiB n-gram table left a 1 GiB cache; docs/benchmarks.md section 230).
    /// The values the CPU's expert groups exchange with the rest of the graph do (each layer keeps its own).
    /// </summary>
    private static HashSet<string> DiskExpertGroups(Dictionary<string, int> groupDevice, Dictionary<string, long> groupBytes, Dictionary<string, long> mappedBytes,
        Dictionary<string, long> transfers, PlacementOptions options, int fallbackSlot, bool splitExperts, long[] used)
    {
        if (options.Compile.DiskExperts is not { } store || !splitExperts || options.Fallback is not { } fallback || fallback.Device.Info.Kind != DeviceKind.Cpu)
        {
            return [];
        }

        var groups = groupDevice.Where(kv => kv.Value == fallbackSlot && IsExpertGroup(kv.Key)).Select(kv => kv.Key).ToHashSet();
        long expertBytes = groups.Sum(g => groupBytes[g]);
        long tableBytes = fallback.Device.UsesMappedWeightsInPlace
            ? groupDevice.Where(kv => kv.Value == fallbackSlot && IsTableGroup(kv.Key)).Sum(kv => mappedBytes.GetValueOrDefault(kv.Key)) : 0;
        long otherBytes = Math.Max(0, used[fallbackSlot] - expertBytes - tableBytes) + groups.Sum(g => transfers.GetValueOrDefault(g));
        long available = fallback.MemoryLimit ?? fallback.Device.AvailableMemory;
        return store.Decide(expertBytes, otherBytes, available) ? groups : [];
    }

    /// <summary>
    /// The placement group of every node: its own group, or with a fallback device, for the gathers of a lookup table (a weight that only
    /// <c>Gather</c> reads, as its table input) that group plus <see cref="TableGroupSuffix"/>, and with <paramref name="splitExperts"/>, for
    /// the routed experts of a layer (<see cref="ExpertNodes"/>) that group plus <see cref="ExpertGroupSuffix"/>.
    /// </summary>
    private static Func<Node, string> GroupKeys(ComputeGraph graph, bool hasFallback, bool splitExperts)
    {
        if (!hasFallback)
        {
            return static n => n.Group;
        }

        var tableKeys = TableGroupKeys(graph);
        if (!splitExperts)
        {
            return tableKeys;
        }

        var experts = ExpertNodes(graph);
        if (experts.Count == 0)
        {
            return tableKeys;
        }

        return n => experts.Contains(n) ? n.Group + ExpertGroupSuffix : tableKeys(n);
    }

    /// <summary>The lookup tables: the weights that only <c>Gather</c> reads, as its table input.</summary>
    internal static HashSet<WeightInfo> TableWeights(ComputeGraph graph)
    {
        var gatherOnly = new Dictionary<WeightInfo, bool>();
        foreach (var n in graph.Nodes)
        {
            for (int i = 0; i < n.Inputs.Length; i++)
            {
                if (n.Inputs[i].Weight is { } w)
                {
                    bool gathered = IsTableGather(n) && i == 0;
                    gatherOnly[w] = gatherOnly.TryGetValue(w, out bool before) ? before && gathered : gathered;
                }
            }
        }

        return gatherOnly.Where(kv => kv.Value).Select(kv => kv.Key).ToHashSet();
    }

    /// <summary>The gathers of lookup tables in groups of their own (<see cref="TableGroupSuffix"/>), every other node in its group.</summary>
    private static Func<Node, string> TableGroupKeys(ComputeGraph graph)
    {
        var tables = TableWeights(graph);
        var inTable = new HashSet<Node>(graph.Nodes.Where(n => IsTableGather(n) && n.Inputs[0].Weight is { } table && tables.Contains(table)));
        if (inTable.Count == 0)
        {
            return static n => n.Group;
        }

        // The index computations that only feed a table's gathers (slices, reshapes of the ids) join them, so the table's device does not
        // alternate with the layer's for every gather. Nodes with weights or states, and graph outputs, stay where they are.
        var consumers = new Dictionary<Value, List<Node>>();
        foreach (var n in graph.Nodes)
        {
            foreach (var v in n.Inputs)
            {
                if (!consumers.TryGetValue(v, out var list))
                {
                    consumers[v] = list = [];
                }

                list.Add(n);
            }
        }

        var graphOutputs = graph.Outputs.Values.ToHashSet();
        for (int i = graph.Nodes.Count - 1; i >= 0; i--)
        {
            var n = graph.Nodes[i];
            bool feedsOnlyTables = !inTable.Contains(n) && n.Outputs.Length > 0
                && n.Inputs.All(v => v.Weight is null && v.State is null)
                && n.Outputs.All(v => !graphOutputs.Contains(v) && consumers.TryGetValue(v, out var users) && users.All(u => inTable.Contains(u) && u.Group == n.Group));
            if (feedsOnlyTables)
            {
                inTable.Add(n);
            }
        }

        return n => inTable.Contains(n) ? n.Group + TableGroupSuffix : n.Group;
    }

    private static bool IsTableGather(Node n) => n.Op.Name == "Gather";

    /// <summary>
    /// The routed-expert nodes of every mixture-of-experts layer: the expert-indexed products (<c>MatMulId</c>) whose weight bank holds more
    /// experts than a row selects, and, in the same group, the nodes between them: weightless nodes that read a value they produce, the
    /// expert inputs or weights (activations, slices), and nodes whose outputs only they read (per-expert bias gathers). The router, the
    /// weighting of the slots and the shared experts stay in the layer's group.
    /// </summary>
    private static HashSet<Node> ExpertNodes(ComputeGraph graph)
    {
        var region = new HashSet<Node>(graph.Nodes.Where(IsRoutedExpertProduct));
        if (region.Count == 0)
        {
            return region;
        }

        var groups = region.Select(n => n.Group).ToHashSet();
        // The ids and slot masks of an expert bank split over several buffers (Graph.Optimization.WeightSplitting, #758) join the pieces.
        region.UnionWith(graph.Nodes.Where(n => groups.Contains(n.Group) && n.Attributes.Get(Graph.Optimization.WeightSplitting.ExpertIdsAttribute, false)));
        var boundary = new HashSet<Value>(region.SelectMany(n => n.Inputs).Where(v => v.Weight is null && (v.Producer is null || !region.Contains(v.Producer))));
        var consumers = new Dictionary<Value, List<Node>>();
        foreach (var n in graph.Nodes)
        {
            foreach (var v in n.Inputs)
            {
                if (!consumers.TryGetValue(v, out var list))
                {
                    consumers[v] = list = [];
                }

                list.Add(n);
            }
        }

        var graphOutputs = graph.Outputs.Values.ToHashSet();
        bool InRegionOrBoundary(Value v) => v.Weight is not null || boundary.Contains(v) || (v.Producer is { } p && region.Contains(p));
        // A value of the layer that only `reader` reads, produced from weights and the region's inputs alone (collected into `side`).
        bool IsSideInput(Value v, Node reader, List<Node> side)
        {
            if (v.Producer is not { } p || region.Contains(p) || !groups.Contains(p.Group) || p.Outputs.Length != 1 || p.Writes.Length > 0
                || p.Op.Category == OpCategory.ControlFlow || graphOutputs.Contains(v) || !consumers.TryGetValue(v, out var users) || users.Any(u => u != reader)
                || !p.Inputs.All(i => i.State is null && (i.Weight is not null || boundary.Contains(i))))
            {
                return false;
            }

            side.Add(p);
            return true;
        }

        bool changed = true;
        while (changed)
        {
            changed = false;
            foreach (var n in graph.Nodes)
            {
                if (region.Contains(n) || !groups.Contains(n.Group) || n.Outputs.Length == 0 || n.Writes.Length > 0
                    || n.Op.Category == OpCategory.ControlFlow || n.Inputs.Any(v => v.State is not null) || n.Outputs.Any(graphOutputs.Contains))
                {
                    continue;
                }

                // Forward: a weightless node fed by the region (an activation, a bias add), with the side nodes that only it reads and that
                // read only weights and the region's inputs (the per-expert bias gather before the add). Backward: a node only the region reads.
                var side = new List<Node>();
                bool fedByRegion = n.Inputs.All(v => v.Weight is null) && n.Inputs.Any(v => v.Producer is { } p && region.Contains(p))
                    && n.Inputs.All(v => InRegionOrBoundary(v) || IsSideInput(v, n, side));
                bool onlyFeedsRegion = n.Inputs.All(InRegionOrBoundary) && n.Outputs.All(o => consumers.TryGetValue(o, out var users) && users.All(region.Contains));
                if (fedByRegion || onlyFeedsRegion)
                {
                    region.Add(n);
                    if (fedByRegion)
                    {
                        region.UnionWith(side);
                    }

                    changed = true;
                }
            }
        }

        ExtendToSlotReductions(region, groups, consumers, graphOutputs);
        return region;
    }

    /// <summary>
    /// The next-layer expert predictions (<see cref="Experts.ExpertPrediction"/>): every <c>ExpertPrefetch</c> node and the copied router nodes
    /// whose outputs only predictions read. They run on the CPU fallback, in segments of their own, so the layers' segments stay as they are.
    /// Where the copy stays on the layer's device (<see cref="OnLayerDevice"/>) it has a segment of its own there.
    /// </summary>
    internal static HashSet<Node> PredictionNodes(ComputeGraph graph)
    {
        var prediction = new HashSet<Node>(graph.Nodes.Where(n => n.Op == StandardOps.ExpertPrefetch));
        if (prediction.Count == 0)
        {
            return prediction;
        }

        var consumers = new Dictionary<Value, List<Node>>();
        foreach (var n in graph.Nodes)
        {
            foreach (var v in n.Inputs)
            {
                if (!consumers.TryGetValue(v, out var list))
                {
                    consumers[v] = list = [];
                }

                list.Add(n);
            }
        }

        var graphOutputs = graph.Outputs.Values.ToHashSet();
        for (int i = graph.Nodes.Count - 1; i >= 0; i--)
        {
            var n = graph.Nodes[i];
            if (!prediction.Contains(n) && n.Writes.Length == 0 && n.Outputs.Any(consumers.ContainsKey) && !n.Outputs.Any(graphOutputs.Contains)
                && n.Outputs.All(o => !consumers.TryGetValue(o, out var users) || users.All(prediction.Contains)))
            {
                prediction.Add(n);
            }
        }

        return prediction;
    }

    /// <summary>
    /// The <paramref name="prediction"/> nodes that run on their layer's device instead of the CPU fallback: what the prefetches marked
    /// <see cref="Experts.ExpertPrediction.OnLayerDeviceAttribute"/> are computed from.
    /// </summary>
    private static HashSet<Node> OnLayerDevice(HashSet<Node> prediction)
    {
        var nodes = new HashSet<Node>();
        var pending = new Stack<Node>(prediction.Where(n => n.Attributes.Get(Experts.ExpertPrediction.OnLayerDeviceAttribute, false)));
        while (pending.Count > 0)
        {
            foreach (var v in pending.Pop().Inputs)
            {
                if (v.Producer is { } p && prediction.Contains(p) && nodes.Add(p))
                {
                    pending.Push(p);
                }
            }
        }

        return nodes;
    }

    /// <summary>
    /// Adds the weightless chains that reduce the region's per-slot outputs (the weighting of the k slots and their sum), so the fallback
    /// returns one row per token instead of k: a chain is followed for a few nodes of the same group and taken only when it ends in a node with
    /// fewer elements per row than the region value it started from.
    /// </summary>
    private static void ExtendToSlotReductions(HashSet<Node> region, HashSet<string> groups, Dictionary<Value, List<Node>> consumers, HashSet<Value> graphOutputs)
    {
        const int MaxChain = 4;
        var exits = region.SelectMany(n => n.Outputs).Where(o => consumers.TryGetValue(o, out var users) && users.Any(u => !region.Contains(u))).ToList();
        foreach (var start in exits)
        {
            long startElements = RowElements(start.Shape);
            var chain = new List<Node>();
            var value = start;
            while (chain.Count < MaxChain && consumers.TryGetValue(value, out var users) && users.Count == 1)
            {
                var n = users[0];
                if (region.Contains(n) || !groups.Contains(n.Group) || n.Outputs.Length != 1 || n.Writes.Length > 0 || n.Op.Category == OpCategory.ControlFlow
                    || n.Inputs.Any(v => v.Weight is not null || v.State is not null) || graphOutputs.Contains(n.Output))
                {
                    break;
                }

                chain.Add(n);
                if (RowElements(n.Output.Shape) < startElements)
                {
                    region.UnionWith(chain);
                    break;
                }

                value = n.Output;
            }
        }
    }

    /// <summary>Elements per row: the product of the fixed dimensions after the first.</summary>
    private static long RowElements(Shape shape)
    {
        long elements = 1;
        for (int i = 1; i < shape.Rank; i++)
        {
            elements *= shape[i].IsSymbolic ? 1 : shape[i].Fixed;
        }

        return elements;
    }

    /// <summary>
    /// Whether <paramref name="n"/> is an expert-indexed product over a weight bank with more experts than a row selects, so that a row reads
    /// only part of the weight (routed experts, as opposed to a bank every row runs through, such as shared experts with constant ids).
    /// </summary>
    internal static bool IsRoutedExpertProduct(Node n)
        => n.Op.Name == "MatMulId" && n.Inputs.Length == 3 && n.Inputs[1].Weight is { } w && w.Shape.Rank == 3 && !w.Shape[0].IsSymbolic
           && n.Inputs[2].Shape is { Rank: 2 } ids && !ids[1].IsSymbolic && w.Shape[0].Fixed > ids[1].Fixed;

    /// <summary>
    /// Bytes a pipeline device holds for each weight (<see cref="IComputeDevice.ResidentWeightBytes"/>, #1576): the largest answer of the
    /// pipeline devices (a group may land on any of them), at most the stored bytes; the stored bytes without pipeline devices.
    /// </summary>
    private static Func<WeightInfo, long> ResidentWeightBytes(ComputeGraph graph, IEnumerable<IComputeDevice> pipeline, CompileOptions compile)
    {
        var devices = pipeline.Distinct().ToList();
        if (devices.Count == 0)
        {
            return w => w.ByteSize;
        }

        var readers = new Dictionary<WeightInfo, List<Node>>();
        foreach (var n in graph.Nodes)
        {
            foreach (var v in n.Inputs)
            {
                if (v.Weight is { } w)
                {
                    if (!readers.TryGetValue(w, out var list))
                    {
                        readers[w] = list = [];
                    }

                    if (list.Count == 0 || list[^1] != n)
                    {
                        list.Add(n);
                    }
                }
            }
        }

        return w => Math.Min(w.ByteSize, devices.Max(d => d.ResidentWeightBytes(w, readers.TryGetValue(w, out var r) ? r : [], compile)));
    }

    /// <summary>
    /// Bytes of weights and state per placement group (each weight and state counted once, in its first group), groups in graph order: as
    /// stored (<c>Bytes</c>; what the fallback and streamed compilations hold), as mapped from files (<c>Mapped</c>), and as a pipeline device
    /// holds them (<c>Device</c>: weights by <paramref name="residentBytes"/>).
    /// </summary>
    private static (List<string> Order, Dictionary<string, long> Bytes, Dictionary<string, long> Mapped, Dictionary<string, long> Device) MeasureGroups(
        ComputeGraph graph, CompileOptions compile, Func<Node, string> groupOf, Func<WeightInfo, long> residentBytes)
    {
        var order = new List<string>();
        var bytes = new Dictionary<string, long>();
        var mapped = new Dictionary<string, long>();
        var device = new Dictionary<string, long>();
        var seenWeights = new HashSet<WeightInfo>();
        var seenStates = new HashSet<StateDefinition>();
        foreach (var n in graph.Nodes)
        {
            string group = groupOf(n);
            if (!bytes.ContainsKey(group))
            {
                bytes[group] = 0;
                mapped[group] = 0;
                device[group] = 0;
                order.Add(group);
            }

            foreach (var v in n.Inputs)
            {
                // A weight another compiled model already holds (shared weights) takes no new memory.
                if (v.Weight is { } w && seenWeights.Add(w) && compile.SharedWeights?.IsResident(w) != true)
                {
                    bytes[group] += w.ByteSize;
                    device[group] += residentBytes(w);
                    if (w.Source.TryGetPointer() != 0)
                    {
                        mapped[group] += w.ByteSize;
                    }
                }

                if (v.State is { } s && seenStates.Add(s))
                {
                    long state = StateBytes(s, compile);
                    bytes[group] += state;
                    device[group] += state;
                }
            }
        }

        return (order, bytes, mapped, device);
    }

    /// <summary>
    /// Greedy fill in graph order: a group moves to the next pipeline device when it does not fit the current one, or when the
    /// current one already holds its share. Groups that fit nowhere go to the fallback slot. A lookup table's group
    /// (<see cref="TableGroupSuffix"/>) that does not fit the current device goes to the fallback slot and the fill continues where it was;
    /// tables larger than every device do not count toward the shares. <c>used</c> receives the bytes placed on each slot.
    /// </summary>
    /// <summary>
    /// The fallback segments that hold only routed experts (and views of their values), each with the slot of the device before it when that device streams weights and
    /// runs every node of the segment (<see cref="PlacementPlan.StreamedSegments"/>).
    /// </summary>
    private static Dictionary<int, int> StreamedSegments(List<GraphSegment> segments, List<DeviceSlot> slots, int fallbackSlot, Func<Node, string> groupOf,
        HashSet<Node> prediction)
    {
        var streamed = new Dictionary<int, int>();
        for (int i = 1; i < segments.Count; i++)
        {
            var segment = segments[i];
            // The device of the segment before, past the next-layer predictions' CPU segments (experts on disk) between it and this one.
            int before = i - 1;
            while (before > 0 && segments[before].Nodes.All(prediction.Contains))
            {
                before--;
            }

            int device = segments[before].DeviceSlot;
            if (segment.DeviceSlot != fallbackSlot || device == fallbackSlot || !slots[device].Device.StreamsWeights
                || !segment.Nodes.All(n => (IsExpertGroup(groupOf(n)) || n.Op.Category == OpCategory.View) && slots[device].Device.Supports(n).IsSupported))
            {
                continue;
            }

            streamed[i] = device;
        }

        return streamed;
    }

    /// <summary>
    /// Per routed-expert group: the bytes of its expert banks' share that a sparse GPU compilation holds (<see cref="CompileOptions.SparseExpertSlots"/>:
    /// the experts <paramref name="rows"/> rows can select, when that is a small part of the bank, see <see cref="CompiledModel.SparseMinExpertsPerSlot"/>),
    /// which the devices keep free for the largest moved group.
    /// </summary>
    private static Dictionary<string, long> SparseExpertBytes(ComputeGraph graph, Func<Node, string> groupOf, int rows)
    {
        var bytes = new Dictionary<string, long>();
        foreach (var n in graph.Nodes)
        {
            if (n.Op.Name == "MatMulId" && n.Inputs[1].Weight is { } w && IsExpertGroup(groupOf(n)) && n.Inputs[2].Shape is { Rank: 2 } ids && !ids[1].IsSymbolic
                && w.Shape[0] is { IsSymbolic: false } experts && experts.Fixed > 0)
            {
                long slots = rows * ids[1].Fixed;
                if (slots <= experts.Fixed / CompiledModel.SparseMinExpertsPerSlot)
                {
                    bytes[groupOf(n)] = bytes.GetValueOrDefault(groupOf(n)) + w.ByteSize / experts.Fixed * slots;
                }
            }
        }

        return bytes;
    }

    /// <summary>The part of a device's reserve (<see cref="PlacementOptions.DeviceReserveBytes"/>) that covers activations: only what they need beyond it is kept free in addition.</summary>
    private const long ActivationsInReserve = 256L << 20;

    /// <summary>
    /// Activation arena of a compiled segment per byte of live graph values, in tenths: kernels keep half-precision copies of GEMM inputs,
    /// sorted expert rows and split-K workspace next to the values. Measured at 2048 rows on CUDA: 2.5 (Qwen3.8-Flash-Next), 2.8 (Qwen3.6-35B-A3B);
    /// docs/benchmarks.md section 233.
    /// </summary>
    private const long ArenaPerLiveBytesTenths = 25;

    private static Dictionary<string, int> AssignGroups(List<string> groupOrder, Dictionary<string, long> groupBytes, Dictionary<string, long> deviceBytes,
        Dictionary<string, long> mappedBytes,
        Dictionary<string, long> transfers, SegmentMemoryEstimator estimator, bool stream,
        Dictionary<string, long> sparseBytes, PlacementOptions options, int slotCount, int fallbackSlot, out long[] used, out long overhead)
    {
        var expertGroups = groupOrder.Where(IsExpertGroup).ToList();
        var pinned = new HashSet<string>();
        // Routed experts go to the fallback layer by layer, from the first layer on, until every other group fits the devices. Each moved
        // group adds device buffers for the values that cross it (SegmentMemoryEstimator: shared between the segments where the device shares them,
        // with the activation arena beyond the reserve's part), the devices then also hold the graph outputs, and with
        // streaming (prefill on the GPU) the largest moved group's weights, and with sparse compilations (decode split between the CPU and the
        // GPU) the experts a small pass selects; a fill is repeated with the room the groups it moved need.
        // A moved group splits its layer into one more device segment (its own streams, launch recordings and graphs, library workspace:
        // PlacementOptions.SegmentReserve each) and, with streaming, adds a streamed compilation with copies of the exchanged values; the
        // streamed compilations share those buffers (they run one at a time), so they count once.
        int perGroup = stream ? 2 : 1;
        long segmentReserve = options.SegmentReserve;
        long Overhead(IReadOnlyDictionary<string, int> placed)
        {
            var moved = Moved(placed);
            if (moved.Count == 0)
            {
                return 0;
            }

            var (io, arena) = estimator.Estimate(placed, stream);
            return io + Math.Max(0, arena * ArenaPerLiveBytesTenths / 10 - ActivationsInReserve) + moved.Count * segmentReserve * perGroup
              + (stream ? moved.Max(g => transfers.GetValueOrDefault(g)) + Math.Clamp(options.StreamBuffers, 1, 2) * moved.Max(g => groupBytes[g]) : 0)
              + moved.Select(g => sparseBytes.GetValueOrDefault(g)).DefaultIfEmpty(0).Max();
        }

        List<string> Moved(IReadOnlyDictionary<string, int> placed) => [.. placed.Where(kv => kv.Value == fallbackSlot && IsExpertGroup(kv.Key)).Select(kv => kv.Key)];
        Dictionary<string, int> groupDevice;
        while (true)
        {
            groupDevice = FillGroups(groupOrder, groupBytes, deviceBytes, mappedBytes, options, slotCount, fallbackSlot, pinned, Overhead(pinned.ToDictionary(g => g, _ => fallbackSlot)), out used);
            for (int repeat = 0; repeat < 3; repeat++)
            {
                var moved = Moved(groupDevice);
                var refill = FillGroups(groupOrder, groupBytes, deviceBytes, mappedBytes, options, slotCount, fallbackSlot, pinned, Overhead(groupDevice), out var refillUsed);
                bool stable = Moved(refill).ToHashSet().SetEquals(moved);
                groupDevice = refill;
                used = refillUsed;
                if (stable)
                {
                    break;
                }
            }

            if (!SpillsBesidesExperts(groupDevice, fallbackSlot) || pinned.Count == expertGroups.Count)
            {
                break;
            }

            pinned.Add(expertGroups[pinned.Count]);
        }

        overhead = Overhead(groupDevice);
        return groupDevice;
    }

    /// <summary>
    /// Per pipeline device that uses memory-mapped weights in place (<see cref="IComputeDevice.UsesMappedWeightsInPlace"/>): the bytes of the
    /// mapped weights placed on it beyond what its available memory holds next to its other bytes, which decoding pages in from the file
    /// (<see cref="PlacementPlan.PagedBytesPerSlot"/>). Devices without such bytes are left out.
    /// </summary>
    private static Dictionary<int, long> PagedBytes(Dictionary<string, int> groupDevice, Dictionary<string, long> groupBytes, Dictionary<string, long> mappedBytes,
        HashSet<string> diskGroups, PlacementOptions options)
    {
        var paged = new Dictionary<int, long>();
        for (int i = 0; i < options.Devices.Count; i++)
        {
            var d = options.Devices[i];
            if (d.MemoryLimit is not null || !d.Device.UsesMappedWeightsInPlace)
            {
                continue;
            }

            var groups = groupDevice.Where(kv => kv.Value == i && !diskGroups.Contains(kv.Key)).Select(kv => kv.Key).ToList();
            long mapped = groups.Sum(g => mappedBytes.GetValueOrDefault(g));
            long other = groups.Sum(g => groupBytes[g]) - mapped;
            long beyond = mapped - Math.Max(0, d.Device.AvailableMemory - options.DeviceReserveBytes - other);
            if (beyond > 0)
            {
                paged[i] = beyond;
            }
        }

        return paged;
    }

    /// <summary>
    /// Bytes at the compile bounds of the values each routed-expert group exchanges with the rest of the graph (they need device buffers on
    /// the other side when the group runs on the fallback).
    /// </summary>
    private static Dictionary<string, long> MeasureExpertTransfers(ComputeGraph graph, CompileOptions compile, Func<Node, string> groupOf)
    {
        var transfers = new Dictionary<string, long>();
        var groupOfValue = new Dictionary<Value, string>();
        foreach (var n in graph.Nodes)
        {
            foreach (var o in n.Outputs)
            {
                groupOfValue[o] = groupOf(n);
            }
        }

        var counted = new HashSet<(string, Value)>();
        foreach (var n in graph.Nodes)
        {
            string group = groupOf(n);
            foreach (var v in n.Inputs)
            {
                if (v.Weight is not null || v.State is not null || !groupOfValue.TryGetValue(v, out string? producer) || producer == group)
                {
                    continue;
                }

                // A value crossing into or out of an expert group.
                foreach (string g in new[] { group, producer }.Where(IsExpertGroup))
                {
                    if (counted.Add((g, v)))
                    {
                        transfers[g] = transfers.GetValueOrDefault(g) + ValueBytes(v, compile);
                    }
                }
            }
        }

        return transfers;
    }

    /// <summary>Whether a group other than routed experts or lookup tables went to the fallback slot.</summary>
    private static bool SpillsBesidesExperts(Dictionary<string, int> groupDevice, int fallbackSlot)
        => fallbackSlot >= 0 && groupDevice.Any(kv => kv.Value == fallbackSlot && !IsExpertGroup(kv.Key) && !IsTableGroup(kv.Key));

    private static bool IsExpertGroup(string group) => group.EndsWith(ExpertGroupSuffix, StringComparison.Ordinal);

    /// <summary>
    /// One greedy fill (see <see cref="AssignGroups"/>) with the <paramref name="pinned"/> groups on the fallback slot; they do not count toward
    /// the shares. <paramref name="overhead"/> bytes are kept free on every device.
    /// On a device that uses memory-mapped weights in place (<see cref="IComputeDevice.UsesMappedWeightsInPlace"/>, the CPU) the mapped weights
    /// (<paramref name="mappedBytes"/>) are file-backed page cache the kernel can reclaim and read again: they count against the physical
    /// memory (<see cref="DeviceInfo.TotalMemory"/>), and only the other bytes (copies, states) against the available memory. A slot's
    /// <see cref="DeviceSlot.MemoryLimit"/> stays a cap on all bytes.
    /// Pipeline devices are filled with the bytes they hold (<paramref name="deviceBytes"/>, #1576), the fallback slot with the stored ones
    /// (<paramref name="groupBytes"/>).
    /// </summary>
    private static Dictionary<string, int> FillGroups(List<string> groupOrder, Dictionary<string, long> groupBytes, Dictionary<string, long> deviceBytes,
        Dictionary<string, long> mappedBytes, PlacementOptions options,
        int slotCount, int fallbackSlot, HashSet<string> pinned, long overhead, out long[] used)
    {
        int nPipe = options.Devices.Count;
        var capacity = new long[nPipe];
        var physical = new long[nPipe];
        var inPlace = new bool[nPipe];
        var share = new double[nPipe];
        for (int i = 0; i < nPipe; i++)
        {
            var d = options.Devices[i];
            capacity[i] = Math.Max(0, (d.MemoryLimit ?? d.Device.AvailableMemory) - options.DeviceReserveBytes - overhead);
            inPlace[i] = d.MemoryLimit is null && d.Device.UsesMappedWeightsInPlace;
            physical[i] = inPlace[i] ? Math.Max(capacity[i], d.Device.Info.TotalMemory - options.DeviceReserveBytes - overhead) : capacity[i];
            share[i] = d.Weight ?? capacity[i];
        }

        // Bytes of each device that need room in its available memory (all of them, except mapped weights on an in-place device).
        var resident = new long[nPipe];
        var placed = new long[slotCount];
        used = placed;
        long Resident(int i, string g) => inPlace[i] ? Math.Max(0, deviceBytes[g] - mappedBytes.GetValueOrDefault(g)) : deviceBytes[g];
        bool Fits(int i, string g) => resident[i] + Resident(i, g) <= capacity[i] && placed[i] + deviceBytes[g] <= physical[i];

        long largest = nPipe > 0 ? physical.Max() : 0;
        bool Offloaded(string g) => fallbackSlot >= 0 && IsTableGroup(g) && deviceBytes[g] > largest;
        long total = deviceBytes.Where(kv => !Offloaded(kv.Key) && !pinned.Contains(kv.Key)).Sum(kv => kv.Value);

        double shareSum = share.Sum();
        var target = new long[nPipe];
        for (int i = 0; i < nPipe; i++)
        {
            target[i] = shareSum > 0 ? (long)Math.Ceiling(total * (share[i] / shareSum)) : 0;
        }

        var groupDevice = new Dictionary<string, int>();
        int cur = 0;
        foreach (var g in groupOrder)
        {
            long b = deviceBytes[g];
            if (pinned.Contains(g) || (fallbackSlot >= 0 && IsTableGroup(g) && (cur >= nPipe || !Fits(cur, g))))
            {
                groupDevice[g] = fallbackSlot;
                used[fallbackSlot] += groupBytes[g];
                continue;
            }

            while (cur < nPipe && (!Fits(cur, g) || (used[cur] > 0 && used[cur] + b / 2 > target[cur] && cur < nPipe - 1)))
            {
                cur++;
            }

            int slot;
            if (cur < nPipe)
            {
                slot = cur;
            }
            else if (fallbackSlot >= 0)
            {
                slot = fallbackSlot;
            }
            else
            {
                throw new InsufficientMemoryException(
                    $"Model does not fit: needs {total / (1024.0 * 1024 * 1024):F2} GiB, group '{g}' ({b / (1024.0 * 1024 * 1024):F2} GiB) has no room and no fallback device is configured."
                    + string.Concat(options.Devices.Select(d => UnifiedMemory.RefusalNote(d.Device.Info.Name, d.Device.GetMemoryInfo(), total + options.DeviceReserveBytes + overhead))));
            }

            groupDevice[g] = slot;
            used[slot] += slot < nPipe ? b : groupBytes[g];
            if (slot < nPipe)
            {
                resident[slot] += Resident(slot, g);
            }
        }

        return groupDevice;
    }

    private static bool IsTableGroup(string group) => group.EndsWith(TableGroupSuffix, StringComparison.Ordinal);

    /// <summary>Nodes reading or writing host-only values (strings).</summary>
    private static bool IsHostOnly(Node n) => n.Inputs.Concat(n.Outputs).Any(v => v.Type.Kind == DataTypeKind.String);

    /// <summary>Device of every node: its group's device, the fallback for ops that device cannot run, and views follow their input.</summary>
    private static int[] AssignNodes(ComputeGraph graph, List<DeviceSlot> slots, Dictionary<string, int> groupDevice, int fallbackSlot, Func<Node, string> groupOf,
        HashSet<Node> prediction)
    {
        var onLayerDevice = OnLayerDevice(prediction);
        var nodeSlot = new int[graph.Nodes.Count];
        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            var n = graph.Nodes[i];
            int s = prediction.Contains(n) && !onLayerDevice.Contains(n) && fallbackSlot >= 0 ? fallbackSlot : groupDevice[groupOf(n)];
            if (n.Op.Category is not (OpCategory.View or OpCategory.ControlFlow) && !slots[s].Device.Supports(n).IsSupported)
            {
                if (fallbackSlot >= 0 && slots[fallbackSlot].Device.Supports(n).IsSupported)
                {
                    s = fallbackSlot;
                }
                else
                {
                    throw new NotSupportedException($"Op {n.Op.Name} (node {n.Id}) is not supported on {slots[s].Device.Info.Name}: {slots[s].Device.Supports(n).Reason}");
                }
            }

            if (IsHostOnly(n) && slots[s].Device.Info.Kind != DeviceKind.Cpu)
            {
                s = fallbackSlot >= 0 && slots[fallbackSlot].Device.Info.Kind == DeviceKind.Cpu && slots[fallbackSlot].Device.Supports(n).IsSupported
                    ? fallbackSlot
                    : throw new NotSupportedException($"Op {n.Op.Name} (node {n.Id}) handles strings, which only a CPU device can hold, and no CPU fallback runs it.");
            }

            nodeSlot[i] = s;
        }

        if (fallbackSlot >= 0)
        {
            KeepStatesOnOneDevice(graph, slots, nodeSlot, fallbackSlot);
        }

        // View ops follow their input's device to avoid needless transfers.
        for (int i = 0; i < graph.Nodes.Count; i++)
        {
            var n = graph.Nodes[i];
            if (n.Op.Category == OpCategory.View && n.Inputs[0].Producer is { } p && !IsHostOnly(n))
            {
                nodeSlot[i] = nodeSlot[IndexOf(graph, p)];
            }
        }

        return nodeSlot;
    }

    /// <summary>
    /// A persistent state (KV cache, recurrent state) lives in exactly one compiled segment, so every node that reads or writes it must run on
    /// the same device: when op support put some of them on the fallback device (attention with ALiBi on a GPU whose kernels lack it, say), the others
    /// that touch the same state follow, as long as the fallback device runs them. A move can split another state, hence the repetition.
    /// </summary>
    private static void KeepStatesOnOneDevice(ComputeGraph graph, List<DeviceSlot> slots, int[] nodeSlot, int fallbackSlot)
    {
        bool changed = true;
        while (changed)
        {
            changed = false;
            var statesOfNode = new Dictionary<StateDefinition, List<int>>();
            for (int i = 0; i < graph.Nodes.Count; i++)
            {
                if (graph.Nodes[i].Op.Category is OpCategory.View or OpCategory.ControlFlow)
                {
                    continue;   // views follow their input's device
                }

                foreach (var input in graph.Nodes[i].Inputs)
                {
                    if (input.State is { } state)
                    {
                        if (!statesOfNode.TryGetValue(state, out var users))
                        {
                            statesOfNode[state] = users = [];
                        }

                        users.Add(i);
                    }
                }
            }

            foreach (var users in statesOfNode.Values)
            {
                if (users.Select(i => nodeSlot[i]).Distinct().Count() < 2)
                {
                    continue;
                }

                foreach (int i in users.Where(i => nodeSlot[i] != fallbackSlot))
                {
                    var node = graph.Nodes[i];
                    if (!slots[fallbackSlot].Device.Supports(node).IsSupported)
                    {
                        throw new NotSupportedException($"Op {node.Op.Name} (node {node.Id}) shares a state with nodes that only run on {slots[fallbackSlot].Device.Info.Name}, which does not support it: {slots[fallbackSlot].Device.Supports(node).Reason}");
                    }

                    nodeSlot[i] = fallbackSlot;
                    changed = true;
                }
            }
        }
    }

    private static int IndexOf(ComputeGraph g, Node n)
    {
        // Node ids are assigned sequentially by the builder, but be robust.
        if (n.Id < g.Nodes.Count && g.Nodes[n.Id] == n)
        {
            return n.Id;
        }

        for (int i = 0; i < g.Nodes.Count; i++)
        {
            if (g.Nodes[i] == n)
            {
                return i;
            }
        }

        throw new InvalidOperationException("Node not in graph.");
    }

    /// <summary>
    /// Device memory a graph needs when compiled with <paramref name="options"/>, before any device is touched: weights, persistent
    /// state (KV caches / recurrent state) and a rough bound for activations and scratch. <paramref name="slots"/> &gt; 1 sizes
    /// the state of a multi-sequence compilation of the single-sequence <paramref name="graph"/> (KV rows for slots · context,
    /// recurrent state per slot). Use it to decide whether a model fits before compiling it.
    /// <paramref name="kvCacheRows"/> &gt; 0 sizes the KV caches of a paged multi-sequence compilation instead (rows shared by all slots; with
    /// one slot, a session's one-slot paged form);
    /// <paramref name="windowCacheRows"/> &gt; 0 sizes the caches only sliding-window attention reads (<see cref="MultiSequence.WindowedCaches"/>)
    /// at that many rows. Weights count their stored bytes (<see cref="WeightInfo.ByteSize"/>) and the graph's constants.
    /// </summary>
    public static ModelFootprint Estimate(ComputeGraph graph, CompileOptions options, int slots = 1, long kvCacheRows = 0, long windowCacheRows = 0)
        => Estimate(graph, options, [], slots, kvCacheRows, windowCacheRows);

    /// <summary>
    /// <see cref="Estimate(ComputeGraph, CompileOptions, int, long, long)"/> for a placement on <paramref name="devices"/>: weights count the bytes
    /// the devices hold for them (<see cref="IComputeDevice.ResidentWeightBytes"/>, the largest answer of the devices, at most the stored bytes,
    /// as <see cref="Plan"/> fills them; #1836), so that NVFP4_GS weights a CUDA device repacks to the planar layout count ~9 % less. The device
    /// answers depend on the compile settings that select the kernels (<see cref="CompileOptions.DisabledFeatures"/>,
    /// <see cref="CompileOptions.MatrixPrecision"/>), which <paramref name="options"/> should carry as the compilation will. No devices: the stored bytes.
    /// </summary>
    /// <param name="graph">The graph.</param>
    /// <param name="options">The compile options.</param>
    /// <param name="devices">The pipeline devices the graph will be placed on (<see cref="PlacementOptions.Devices"/>).</param>
    /// <param name="slots">Sequences of a multi-sequence compilation.</param>
    /// <param name="kvCacheRows">Rows of a paged KV cache shared by all slots, or 0.</param>
    /// <param name="windowCacheRows">Rows of the window-sized caches, or 0.</param>
    public static ModelFootprint Estimate(ComputeGraph graph, CompileOptions options, IEnumerable<DeviceSlot> devices, int slots = 1, long kvCacheRows = 0,
        long windowCacheRows = 0)
    {
        var resident = ResidentWeightBytes(graph, devices.Select(d => d.Device), options);
        var windowed = windowCacheRows > 0 && kvCacheRows > 0 ? MultiSequence.WindowedCaches(graph).Caches : [];
        long weights = 0;
        long states = 0;
        long kvStates = 0;
        var seenW = new HashSet<WeightInfo>();
        var seenS = new HashSet<StateDefinition>();
        var seenC = new HashSet<Value>();
        foreach (var n in graph.Nodes)
        {
            foreach (var v in n.Inputs)
            {
                if (v.Weight is { } w && seenW.Add(w))
                {
                    weights += resident(w);
                }

                // Graph constants (position tables, attention masks) are uploaded as buffers of their own next to the weights: OneFormer
                // swin-large's sine tables and Swin shift masks are 55 MiB (#2468).
                if (v.Kind == ValueKind.Constant && v.ConstantData is { } data && seenC.Add(v))
                {
                    weights += data.Length;
                }

                if (v.State is { } st && seenS.Add(st))
                {
                    if ((slots > 1 || kvCacheRows > 0) && MultiSequence.IsKvState(st))
                    {
                        long rows = windowed.Contains(st) ? windowCacheRows : kvCacheRows > 0 ? kvCacheRows : options.ContextLength * slots;
                        long kv = StateBytes(st, new CompileOptions { MaxTokens = options.MaxTokens, ContextLength = rows, SymbolBounds = options.SymbolBounds });
                        states += kv;
                        kvStates += kv;
                    }
                    else
                    {
                        states += StateBytes(st, options) * Math.Max(1, slots);
                    }
                }
            }
        }

        // Activations: the liveness-packed arena (EstimateArena), the buffers of the graph's inputs and outputs (the logits), and, since device
        // memory is sub-allocated from 256 MiB blocks (the last one is partly empty) and big models need a little extra scratch, the granule
        // and a few percent of the resident size. Shared KV caches are a few large buffers that need no scratch of their own, so they stay
        // out of that share: counted in, a 92 GB default pool of 256 slots (Qwen3-8B-FP8, 2,560 tokens each) added 3.7 GB of activations
        // where 0.55 GB were used, and the pool shrunk to fit then left 7 GB free (benchmarks.md §105).
        long io = graph.Inputs.Concat(graph.Outputs.Values).Distinct().Where(v => v.Kind == ValueKind.Input || v.Kind == ValueKind.Intermediate)
            .Where(v => v.Type.Kind != DataTypeKind.String).Sum(v => ValueBytes(v, options));
        long act = EstimateArena(graph, options) + io + GranuleBytes + ScratchBytes(weights + states - kvStates);
        return new ModelFootprint(weights, states, act);
    }

    /// <summary>
    /// The allowance for the partly empty last block of a device's memory pool that every <see
    /// cref="Estimate(ComputeGraph, CompileOptions, IEnumerable{DeviceSlot}, int, long, long)"/> adds to the activations: the Vulkan allocator
    /// sub-allocates from 256 MiB blocks per device (CUDA allocates each buffer with cuMemAlloc). The pool is the device's, not a
    /// compilation's, so a footprint of several graphs on one device counts it once (<see cref="Tasks.GraphFootprint"/>, #2512).
    /// </summary>
    internal const long GranuleBytes = 256L << 20;

    /// <summary>
    /// Bytes of the split partial buffers a GPU lowering of <paramref name="graph"/> allocates next to its arena (#2512): the f32 partial sums of
    /// K-split GEMMs in three buffers used in rotation, each grown to its largest use (<c>GraphLowerer.SplitScratch</c>; in the arena instead on
    /// devices that order every launch), and the split partials of attention. A K split runs while the output tiles do not fill a few waves
    /// of the device, so the partials are bounded both by a multiple of the GEMM's output and by the device's size:
    /// <see cref="SplitPartialOutputs"/> times the largest f32 product of a node that reads a matrix weight (other than an implicit-GEMM
    /// convolution) or attends, at most <see cref="SplitPartialCapBytes"/>.
    /// RTX 4090 CUDA profile, 76 graphs of speech, OCR, segmentation and video models: 0-95 MiB per graph (whisper-tiny's decoder 33 MiB at a
    /// 2.6 MiB largest product, Kokoro's text encoder 66 at 4.5, OneFormer swin-large 95, the tiny video transformers and VAEs 0-6), each
    /// within this bound. <see cref="Estimate(ComputeGraph, CompileOptions, IEnumerable{DeviceSlot}, int, long, long)"/>'s granule covers them
    /// for one graph; footprints of several graphs count them per graph and the granule once (<see cref="Tasks.GraphFootprint"/>).
    /// </summary>
    /// <param name="graph">The graph.</param>
    /// <param name="options">The symbol bounds.</param>
    internal static long SplitPartialBytes(ComputeGraph graph, CompileOptions options)
    {
        long largest = 0;
        foreach (var n in graph.Nodes)
        {
            if (n.Op.Category == OpCategory.View || s_arenaSplitConvolutions.Contains(n.Op.Name)
                || !(n.Op.Name.EndsWith("Attention", StringComparison.Ordinal) || n.Inputs.Any(v => v.Kind == ValueKind.Weight && v.Shape.Rank >= 2)))
            {
                continue;
            }

            foreach (var o in n.Outputs)
            {
                if (o.Type.Kind != DataTypeKind.String)
                {
                    largest = Math.Max(largest, ValueBytes(o, options) / Math.Max(1, o.Type.ByteSize(1)) * sizeof(float));
                }
            }
        }

        return Math.Min(SplitPartialCapBytes, SplitPartialOutputs * largest);
    }

    /// <summary>
    /// Convolutions lowered as implicit GEMMs (conv_cm / conv_cl), whose K splits keep their partials in the activation arena
    /// (<c>GraphLowerer.EmitConvMatrix</c>), so <see cref="SplitPartialBytes"/> leaves them out: the VAEs, upscalers and text detectors of
    /// #2512's set held no split buffers. Conv1d and ConvTranspose1d run as GEMMs over column matrices and count.
    /// </summary>
    private static readonly HashSet<string> s_arenaSplitConvolutions = new(StringComparer.Ordinal) { "Conv", "DeformConv", "ConvTranspose", "SequenceConv2d" };

    /// <summary>
    /// The split partials per byte of the largest f32 product (<see cref="SplitPartialBytes"/>): three rotating buffers of up to a few times a
    /// product each (and stream-K partials where the lowering adds them). Measured up to 20 times: Pocket TTS's step graph, 81 MiB at a 4 MiB
    /// largest product (three split-K and three stream-K buffers).
    /// </summary>
    private const long SplitPartialOutputs = 24;

    /// <summary>
    /// The most split partial bytes a graph's lowering holds (<see cref="SplitPartialBytes"/>): 95 MiB measured on the RTX 4090's 128 SMs
    /// (OneFormer swin-large). The partials grow with the device's concurrent tiles; on larger GPUs the granule a footprint still counts once
    /// (<see cref="GranuleBytes"/>) covers the difference.
    /// </summary>
    internal const long SplitPartialCapBytes = 96L << 20;

    /// <summary>
    /// The scratch share of <see cref="Estimate(ComputeGraph, CompileOptions, IEnumerable{DeviceSlot}, int, long, long)"/>'s activations for
    /// <paramref name="residentBytes"/> of weights and per-sequence state: a few percent (1/25) of them.
    /// </summary>
    internal static long ScratchBytes(long residentBytes) => residentBytes / 25;

    /// <summary>
    /// Bytes of the activation arena a GPU lowering of <paramref name="graph"/> allocates with <paramref name="options"/> (one buffer: on a device
    /// with a small largest allocation it bounds the rows per pass), from the peak of the values alive at once in the lowering's
    /// dependency-level order (<see cref="ActivationLiveness"/>; graph order counted 1.7-2.6 times less than the CUDA arenas of Swin and
    /// DiNAT segmenters, whose bias gathers and branches the level order hoists: OneFormer swin-large 544 MiB against 267 live in graph
    /// order, 370 in level order, #2468). The lowered arena holds kernel scratch next to the values (half-precision and dense copies of GEMM
    /// inputs, split-K workspace) and reuses freed bytes a dependency level late: on the Q4_K_M GGUFs of Llama-3.2-3B, Qwen3-4B and Gemma 3 1B
    /// at 512 and 2048 rows it measured 1.21-1.33 times the live peak on the Android Adreno Vulkan profile, 1.21-1.37 on Apple family 10 and
    /// 1.41-1.43 on the RTX 4090 CUDA profile (#1153; the earlier bound of four largest outputs counted 4-30 times the arena), so 1.5 times
    /// covers them. Since #2487 the CUDA lowering skips the separate gate / up products of a pair its fused launches serve at every row count
    /// (K-quant pairs), so the CUDA arenas of Llama-3.2-3B / Qwen3-4B are 1.0 / 0.95 times the live peak (Gemma 3 1B's Q5_0 pairs, separate
    /// at 17-1,024 rows: 1.46); the estimate stays device-independent and counts them 1.5 times too. Routed experts add sorted expert rows: 2.5-2.8 times on CUDA (<see cref="ArenaPerLiveBytesTenths"/>), so such graphs count
    /// three times. Two largest intermediate values are the floor for graphs with one dominant node (a node's input and output plus a dense copy),
    /// and so are the values alive at a node plus a scratch matrix the lowering allocates for it that can outweigh them (a Conv1d's im2col
    /// columns, <see cref="ActivationLiveness.NodeScratchBytes"/>: Kokoro's acoustic decoder, 3,680 MiB of CUDA arena against 1,757 MiB live, #2469).
    /// Mask2Former / OneFormer (Swin tiny / large, DiNAT large) at their built sizes: 1.22-1.57 times the level-order peak on the RTX 4090
    /// CUDA profile (1.57: OneFormer dinat-large, whose placement alternatives grow the first lowering's 1.43), 1.18-1.43 on the Adreno
    /// Vulkan profile (#2468). Not in this arena: the split-K partials of devices that do not order every launch, three rotating buffers of
    /// the largest split GEMM's partials (twice its f32 output: 33-92 MiB on those segmenters), which the granule of
    /// <see cref="Estimate(ComputeGraph, CompileOptions, IEnumerable{DeviceSlot}, int, long, long)"/> covers (<see cref="SplitPartialBytes"/> in
    /// footprints of several graphs). The values next to a node's scratch count <c>ActivationLiveness.ScratchValueTenths</c> times (#2512).
    /// </summary>
    internal static long EstimateArena(ComputeGraph graph, CompileOptions options)
    {
        // Graph outputs have buffers of their own (Estimate counts them with the inputs).
        var graphOutputs = graph.Outputs.Values.ToHashSet();
        long maxOut = 0;
        foreach (var n in graph.Nodes)
        {
            if (n.Op.Category == OpCategory.View)
            {
                continue;
            }

            foreach (var o in n.Outputs.Where(o => !graphOutputs.Contains(o)))
            {
                maxOut = Math.Max(maxOut, ValueBytes(o, options));
            }
        }

        var (live, withScratch) = ActivationLiveness.Peaks(graph, options);
        long tenths = graph.Nodes.Any(IsRoutedExpertProduct) ? ArenaPerLiveBytesTenthsWithExperts : ArenaPerLiveBytesTenthsDense;
        return Math.Max(Math.Max(live * tenths / 10, withScratch), 2 * maxOut);
    }

    /// <summary>Lowered arena per live byte of a graph without routed experts, in tenths (<see cref="EstimateArena"/>).</summary>
    private const long ArenaPerLiveBytesTenthsDense = 15;

    /// <summary>Lowered arena per live byte of a graph with routed experts, in tenths (<see cref="EstimateArena"/>).</summary>
    private const long ArenaPerLiveBytesTenthsWithExperts = 30;

    internal static long ValueBytes(Value v, CompileOptions o)
    {
        long elems = 1;
        foreach (var d in v.Shape.Dims)
        {
            elems *= d.IsSymbolic ? Math.Max(1, o.HasBound(d.Symbol!) ? o.Bound(d.Symbol!) : o.MaxTokens) : d.Fixed;
        }

        return v.Type.ByteSize(elems);
    }

    /// <summary>Bytes of a state with its symbolic dimensions bound by <paramref name="o"/>.</summary>
    public static long StateBytes(StateDefinition s, CompileOptions o)
    {
        long elems = 1;
        foreach (var d in s.Shape.Dims)
        {
            elems *= d.IsSymbolic ? o.Bound(d.Symbol!) : d.Fixed;
        }

        return s.Type.ByteSize(elems);
    }

    /// <summary>
    /// Whether <paramref name="n"/> publishes a data-dependent count (its <c>count_symbol</c> attribute names one of the graph's
    /// dynamic symbols).
    /// </summary>
    private static bool PublishesCount(Node n, ComputeGraph graph)
        => n.Op.Category != OpCategory.ControlFlow && n.Attributes.Get("count_symbol", "") is { Length: > 0 } symbol
           && graph.DynamicSymbols.Any(d => d.Key == symbol);

    private static List<GraphSegment> BuildSegments(ComputeGraph graph, int[] nodeSlot, List<DeviceSlot> slots, bool groupCounts, HashSet<Node> prediction)
    {
        // A GPU learns a data-dependent count only when its segment has finished (the count is read back with the outputs); the CPU
        // publishes it as soon as the node has run. Ordered by count level, the counts of one level share a segment, which ends where
        // the level changes; in graph order (SHARPLIGHT_COUNT_LEVELS=0) a node that publishes a count ends its segment.
        var schedule = groupCounts && !CountLevelSchedule.DisabledByEnvironment
            ? CountLevelSchedule.Build(graph, i => slots[nodeSlot[i]].Device.PublishesCountsAtSegmentEnd && graph.Nodes[i].Op.Category != OpCategory.ControlFlow)
            : null;
        var runs = new List<(int Slot, List<Node> Nodes)>();
        int previous = -1;
        foreach (int i in schedule?.Order ?? Enumerable.Range(0, graph.Nodes.Count))
        {
            // A control-flow node runs alone in a host segment.
            bool controlFlow = graph.Nodes[i].Op.Category == OpCategory.ControlFlow;
            bool afterCount = schedule is { } s
                ? previous >= 0 && s.Level[previous] != s.Level[i]
                : runs.Count > 0 && slots[runs[^1].Slot].Device.PublishesCountsAtSegmentEnd && PublishesCount(runs[^1].Nodes[^1], graph);
            // Expert predictions run in segments of their own (the layers' segments and their GPU twins stay as without them).
            bool predictionEdge = runs.Count > 0 && prediction.Contains(runs[^1].Nodes[^1]) != prediction.Contains(graph.Nodes[i]);
            if (runs.Count == 0 || runs[^1].Slot != nodeSlot[i] || controlFlow || runs[^1].Nodes[^1].Op.Category == OpCategory.ControlFlow || afterCount || predictionEdge)
            {
                runs.Add((nodeSlot[i], []));
            }

            runs[^1].Nodes.Add(graph.Nodes[i]);
            previous = i;
        }

        var producerRun = new Dictionary<Value, int>();
        for (int r = 0; r < runs.Count; r++)
        {
            foreach (var n in runs[r].Nodes)
            {
                foreach (var o in n.Outputs)
                {
                    producerRun[o] = r;
                }
            }
        }

        var graphOutputs = graph.Outputs.Values.ToHashSet();
        var segs = new List<GraphSegment>();
        for (int r = 0; r < runs.Count; r++)
        {
            var inputs = new List<Value>();
            var seenIn = new HashSet<Value>();
            foreach (var n in runs[r].Nodes)
            {
                foreach (var v in n.Inputs)
                {
                    if ((v.Kind == ValueKind.Input || (v.Kind == ValueKind.Intermediate && producerRun[v] != r)) && seenIn.Add(v))
                    {
                        inputs.Add(v);
                    }
                }
            }

            var outputs = new List<Value>();
            foreach (var n in runs[r].Nodes)
            {
                foreach (var o in n.Outputs)
                {
                    bool usedLater = graphOutputs.Contains(o);
                    for (int r2 = r + 1; r2 < runs.Count && !usedLater; r2++)
                    {
                        usedLater = runs[r2].Nodes.Any(n2 => n2.Inputs.Contains(o));
                    }

                    if (usedLater)
                    {
                        outputs.Add(o);
                    }
                }
            }

            segs.Add(new GraphSegment
            {
                Graph = graph,
                Index = r,
                Nodes = runs[r].Nodes,
                Inputs = inputs,
                Outputs = outputs,
                DeviceSlot = runs[r].Slot,
            });
        }
        return segs;
    }
}
