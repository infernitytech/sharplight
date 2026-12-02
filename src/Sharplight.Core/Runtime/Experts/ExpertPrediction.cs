using Sharplight.Graph;
using Sharplight.Graph.Optimization;

namespace Sharplight.Runtime.Experts;

/// <summary>
/// Next-layer expert prediction for routed experts on disk: in every layer whose experts are on disk and whose next routed layer's experts
/// are too, the next layer's router (its norm, router product, biases and top-k, copied) is applied to this layer's hidden state, the input
/// of the norm before this layer's experts, and an <see cref="StandardOps.ExpertPrefetch"/> node hands the predicted experts to the store.
/// The nodes run on the CPU right before the layer's expert products; the store submits the predicted reads behind the layer's own (at its
/// next <see cref="ExpertStore.Acquire"/>), so they overlap the layer's expert products and the next layer's attention without delaying
/// the reads the layer waits for. A prediction only decides what is read ahead: results do not change.
/// A layer whose norm works on more than its block input (hyper-connections mix it from all residual streams) has the next layer's mixer
/// copied too; those copies run on the layer's device and only the predicted experts go to the CPU (<see cref="OnLayerDeviceAttribute"/>).
/// </summary>
/// <remarks>
/// The store's <see cref="ExpertStore.PredictionLayers"/> (<see cref="Tasks.TaskLoadOptions.ExpertPredictionLayers"/>) decides how many layers
/// ahead are predicted (0: none). Measurement overrides: <c>SHARPLIGHT_EXPERT_PREDICT</c> <c>0</c> / <c>off</c> adds no nodes, <c>trace</c>
/// adds them but only writes the predictions to the access trace (<c>SHARPLIGHT_EXPERT_TRACE</c>, lines <c>P</c>), any other value predicts
/// at least the next layer; <c>SHARPLIGHT_EXPERT_PREDICT_AHEAD=1|2</c> sets the layers ahead.
/// </remarks>
internal static class ExpertPrediction
{
    /// <summary>The environment variable that switches the prediction.</summary>
    public const string Variable = "SHARPLIGHT_EXPERT_PREDICT";

    /// <summary>
    /// Attribute of an <c>ExpertPrefetch</c> whose copied router runs on its layer's device (in a segment of its own): with a mixer in it the copy costs as much as a
    /// block's other small products, and its input (all residual streams of every row) is too large to hand to the CPU for every layer.
    /// </summary>
    public const string OnLayerDeviceAttribute = "on_layer_device";

    /// <summary>Nodes of a copied router at most (norm, product, bias, score function, selection bias, group limits, top-k).</summary>
    private const int MaxRouterNodes = 48;

    /// <summary>The most routed layers ahead a disk layer predicts.</summary>
    public const int MaxLayers = 2;

    /// <summary>
    /// How many routed layers ahead each disk layer predicts with <paramref name="store"/>: its <see cref="ExpertStore.PredictionLayers"/> (1
    /// without a store), 0 (no prediction), 1 (the next layer) or 2 (also the layer after it, from the same hidden state: its reads get two
    /// layers of compute to finish, for a slow drive; docs/benchmarks.md section 151). <c>SHARPLIGHT_EXPERT_PREDICT_AHEAD=1|2</c> overrides the
    /// count and <see cref="Variable"/> <c>0</c> / <c>off</c> turns the prediction off (another value of it turns it on).
    /// </summary>
    /// <param name="store">The store of the experts on disk, or null.</param>
    public static int LayersFor(ExpertStore? store)
    {
        string? toggle = FeatureToggles.Read(Variable);
        if (toggle is "0" or "off" or "false")
        {
            return 0;
        }

        if (int.TryParse(FeatureToggles.Read("SHARPLIGHT_EXPERT_PREDICT_AHEAD"), out int ahead))
        {
            return Math.Clamp(ahead, 1, MaxLayers);
        }

        int layers = Math.Clamp(store?.PredictionLayers ?? 1, 0, MaxLayers);
        return string.IsNullOrEmpty(toggle) ? layers : Math.Max(1, layers);
    }

    /// <summary>
    /// The admission of read-ahead predictions: <c>SHARPLIGHT_EXPERT_PREDICT_MASS</c> (a share in (0, 1]) admits per row the best ranks whose
    /// normalized router scores reach that share of the row's weight, at most <c>SHARPLIGHT_EXPERT_PREDICT_RANKS</c> (unset: every rank);
    /// without it a row admits a fixed count, <c>SHARPLIGHT_EXPERT_PREDICT_RANKS</c> or by default 5/8 of k (5 of 8; the replay of
    /// docs/benchmarks.md section 145: the best 5 of 8 are right ~90 % of the time, all 8 save a few more waits for ~20 % more bytes read).
    /// </summary>
    public static ExpertAdmission Admission => AdmissionAt(1);

    /// <summary>
    /// The admission of predictions <paramref name="ahead"/> routed layers ahead: <see cref="Admission"/> for the next layer; two layers
    /// ahead <c>SHARPLIGHT_EXPERT_PREDICT_RANKS2</c> when set, else the same as the next layer's.
    /// </summary>
    public static ExpertAdmission AdmissionAt(int ahead)
    {
        bool ranksSet = (ahead >= 2 && int.TryParse(FeatureToggles.Read("SHARPLIGHT_EXPERT_PREDICT_RANKS2"), out int r) && r > 0)
            || (int.TryParse(FeatureToggles.Read("SHARPLIGHT_EXPERT_PREDICT_RANKS"), out r) && r > 0);
        if (float.TryParse(FeatureToggles.Read("SHARPLIGHT_EXPERT_PREDICT_MASS"), System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out float mass) && mass > 0)
        {
            return new ExpertAdmission(ranksSet ? r : int.MaxValue, Math.Min(mass, 1f));
        }

        return new ExpertAdmission(ranksSet ? r : -1, 0);
    }

    /// <summary>Whether a prediction reads ahead (else it is only traced).</summary>
    public static bool ReadsAhead => FeatureToggles.Read(Variable) is not "trace";

    /// <summary>
    /// The graph with prediction nodes for every pair of consecutive routed layers whose experts <paramref name="plan"/> leaves on disk (with
    /// <see cref="LayersFor"/> 2 also for every such layer and the routed layer after the next), or null when there is no such pair (or the
    /// prediction is off).
    /// </summary>
    /// <param name="graph">The graph.</param>
    /// <param name="plan">Its placement.</param>
    /// <param name="store">The store of the experts on disk (<see cref="CompileOptions.DiskExperts"/>), or null.</param>
    public static ComputeGraph? Rewrite(ComputeGraph graph, PlacementPlan plan, ExpertStore? store)
    {
        int ahead = plan.DiskExpertGroups.Count < 2 ? 0 : LayersFor(store);
        if (ahead == 0 || plan.DiskExpertGroups.Count < 2 || graph.Nodes.Any(n => n.Op == StandardOps.ExpertPrefetch))
        {
            return null;
        }

        // The routed expert products of each layer, layers in graph order.
        var layers = new List<(string Group, List<Node> Products)>();
        var byGroup = new Dictionary<string, List<Node>>();
        foreach (var n in graph.Nodes)
        {
            if (!PlacementPlanner.IsRoutedExpertProduct(n))
            {
                continue;
            }

            if (!byGroup.TryGetValue(n.Group, out var products))
            {
                byGroup[n.Group] = products = [];
                layers.Add((n.Group, products));
            }

            products.Add(n);
        }

        var rewriter = new GraphRewriter(graph);
        int predicted = 0;
        for (int i = 0; i + 1 < layers.Count; i++)
        {
            var (group, products) = layers[i];
            if (!plan.DiskExpertGroups.Contains(group + PlacementPlanner.ExpertGroupSuffix) || NormInput(products[0], out bool mixed) is not { } hidden)
            {
                continue;
            }

            // Nearest first: the store submits predictions in the order they come, so the next layer's reads go before the one after.
            var anchor = graph.Nodes[products[0].Id - 1];
            for (int distance = 1; distance <= ahead && i + distance < layers.Count; distance++)
            {
                var (nextGroup, nextProducts) = layers[i + distance];
                if (!plan.DiskExpertGroups.Contains(nextGroup + PlacementPlanner.ExpertGroupSuffix)
                    || !TryRouter(nextProducts[0], out var chain, out var norm, out var topK)
                    || !SameWidth(hidden, norm.Inputs[0]))
                {
                    continue;
                }

                // On the layer's device the copies are a segment of their own: views of the hidden state are copied with them, so the segment
                // reads the value itself and the layer's segment leaves no second form of it.
                var (from, to) = (norm.Inputs[0], hidden);
                if (mixed)
                {
                    (from, to) = (SkipViews(from, chain), SkipViews(to));
                    if (!SameWidth(from, to))
                    {
                        continue;
                    }
                }

                var copies = new Dictionary<Value, Value>();
                Value Map(Value v) => copies.TryGetValue(v, out var c) ? c : v;
                try
                {
                    foreach (var n in chain.OrderBy(n => n.Id))
                    {
                        var inputs = n.Inputs.Select((v, k) => v == from && (mixed || (n == norm && k == 0)) ? to : Map(v)).ToList();
                        var outputs = rewriter.InsertAfter(anchor, n.Op, n.Attributes, inputs, group);
                        for (int k = 0; k < outputs.Length; k++)
                        {
                            copies[n.Outputs[k]] = outputs[k];
                        }
                    }

                    string weights = string.Join(',', nextProducts.Select(p => p.Inputs[1].Weight!.Name).Distinct());
                    rewriter.InsertAfter(anchor, StandardOps.ExpertPrefetch,
                        Attributes.From(("weights", weights), ("group", nextGroup + PlacementPlanner.ExpertGroupSuffix), ("ahead", (long)distance), (OnLayerDeviceAttribute, mixed)),
                        [copies[topK.Outputs[1]], copies[topK.Outputs[0]]], group);
                    predicted++;
                }
                catch (ArgumentException)
                {
                    // A router whose copy does not infer on this hidden state (the widths are checked above, so this is not expected): no
                    // prediction for this pair.
                    continue;
                }
            }
        }

        return predicted > 0 ? rewriter.Build() : null;
    }

    /// <summary>Whether the two values [T, ...] have the same dimensions after the rows.</summary>
    private static bool SameWidth(Value a, Value b)
        => a.Shape.Rank == b.Shape.Rank && Enumerable.Range(1, a.Shape.Rank - 1).All(i => a.Shape[i].Equals(b.Shape[i]));

    /// <summary>The value <paramref name="x"/> is a view of; the view nodes are added to <paramref name="views"/>.</summary>
    private static Value SkipViews(Value x, HashSet<Node>? views = null)
    {
        while (x.Producer is { } p && p.Op.Category == OpCategory.View && p.Inputs.Length == 1)
        {
            views?.Add(p);
            x = p.Inputs[0];
        }

        return x;
    }

    /// <summary>
    /// The input of the norm that the input of <paramref name="product"/> (an expert product) is computed from; null when there is no single
    /// one. <paramref name="mixed"/> tells that more than views lie between them.
    /// </summary>
    private static Value? NormInput(Node product, out bool mixed)
    {
        var x = SkipViews(product.Inputs[0]);
        mixed = x.Producer is not { } p || !IsNorm(p);
        return x.Producer is { } producer && TryChain(producer, product.Group, [], out var norm) ? norm.Inputs[0] : null;
    }

    /// <summary>
    /// The router of <paramref name="product"/>'s layer: the top-k whose indices are the product's ids (through views), and the nodes from the
    /// norm that its scores start from (included) to the top-k. False when the ids do not come from such a router, or the router reads
    /// anything but the norm's input, weights and constants (token ids of hash routing, states).
    /// </summary>
    private static bool TryRouter(Node product, out HashSet<Node> chain, out Node norm, out Node topK)
    {
        chain = [];
        norm = null!;
        topK = null!;
        var ids = product.Inputs[2];
        while (ids.Producer is { } p && p.Op.Name != "TopK")
        {
            if (p.Op.Category != OpCategory.View || p.Inputs.Length != 1)
            {
                return false;
            }

            ids = p.Inputs[0];
        }

        if (ids.Producer is not { } top || top.Outputs.Length != 2 || ids != top.Outputs[1])
        {
            return false;
        }

        topK = top;
        return TryChain(top, product.Group, chain, out norm);
    }

    /// <summary>
    /// The nodes of <paramref name="group"/> from the one norm that <paramref name="end"/> is computed from (included) to it, added to
    /// <paramref name="chain"/>. False when there is no single norm, or the nodes read anything but its input, weights and constants. With
    /// hyper-connections the norm is the one of the block's stream mixer, so the mixer is part of the chain.
    /// </summary>
    private static bool TryChain(Node end, string group, HashSet<Node> chain, out Node norm)
    {
        norm = null!;
        Node? found = IsNorm(end) ? end : null;
        var pending = new Stack<Node>([end]);
        chain.Add(end);
        while (pending.Count > 0)
        {
            var n = pending.Pop();
            var inputs = n == found ? n.Inputs.Skip(1) : n.Inputs;
            foreach (var v in inputs)
            {
                if (v.Kind is ValueKind.Weight or ValueKind.Constant)
                {
                    continue;
                }

                if (v.Producer is not { } p || p.Writes.Length > 0 || p.Op.Category == OpCategory.ControlFlow || p.Inputs.Any(i => i.Kind == ValueKind.State)
                    || p.Group != group)
                {
                    return false;
                }

                if (chain.Contains(p))
                {
                    continue;
                }

                if (IsNorm(p))
                {
                    if (found is not null && found != p)
                    {
                        return false;
                    }

                    found = p;
                }

                chain.Add(p);
                if (chain.Count > MaxRouterNodes)
                {
                    return false;
                }

                pending.Push(p);
            }
        }

        if (found is null)
        {
            return false;
        }

        norm = found;
        return true;
    }

    private static bool IsNorm(Node n) => n.Op.Name is "RmsNorm" or "LayerNorm";
}
