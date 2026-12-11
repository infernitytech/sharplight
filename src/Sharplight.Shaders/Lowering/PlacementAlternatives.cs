namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Checks that a segment lowered under another arena placement rule differs from the first lowering only in where activations lie, and
/// rebinds its launches to the first lowering's buffers (<see cref="KernelProgram.PlacementAlternatives"/>, #608).
/// </summary>
internal static class PlacementAlternatives
{
    /// <summary>Programs with more launches get no alternatives (CUDA orders longer recordings by barrier batches, not by edges).</summary>
    public const int MaxLaunches = 8192;

    /// <summary>
    /// The launches of <paramref name="alternative"/> over <paramref name="program"/>'s buffers, or null when the two differ in anything
    /// but the activation arena's layout (buffers, refs, launch names, nodes, variants or non-pointer arguments), or when the launches equal
    /// those of <paramref name="program"/> or of one of <paramref name="known"/>.
    /// </summary>
    /// <param name="program">The first lowering.</param>
    /// <param name="arena">Its activation arena (the only buffer whose size and offsets may differ).</param>
    /// <param name="alternative">The same segment lowered under another rule.</param>
    /// <param name="alternativeArena">The alternative's arena.</param>
    /// <param name="known">Alternatives already kept.</param>
    public static IReadOnlyList<KernelLaunch>? Map(KernelProgram program, BufferDecl arena, KernelProgram alternative, BufferDecl alternativeArena,
        IReadOnlyList<IReadOnlyList<KernelLaunch>> known)
    {
        if (program.Buffers.Count != alternative.Buffers.Count || program.Launches.Count != alternative.Launches.Count
            || !program.Symbols.SequenceEqual(alternative.Symbols) || program.ResetLaunches.Count != alternative.ResetLaunches.Count)
        {
            return null;
        }

        var buffers = new Dictionary<BufferDecl, BufferDecl>(program.Buffers.Count);
        for (int i = 0; i < program.Buffers.Count; i++)
        {
            var (a, b) = (program.Buffers[i], alternative.Buffers[i]);
            if (!SameBuffer(a, b) || (a == arena) != (b == alternativeArena) || (a != arena && a.Bytes != b.Bytes))
            {
                return null;
            }

            buffers[b] = a;
        }

        buffers[alternative.RuntimeBuffer] = program.RuntimeBuffer;
        if (!SameRefs(program.InputRefs, alternative.InputRefs, buffers) || !SameRefs(program.OutputRefs, alternative.OutputRefs, buffers)
            || !SameRefs(program.ProducedSymbols, alternative.ProducedSymbols, buffers)
            || !program.ScalarSlots.OrderBy(p => p.Key, StringComparer.Ordinal).SequenceEqual(alternative.ScalarSlots.OrderBy(p => p.Key, StringComparer.Ordinal)))
        {
            return null;
        }

        for (int i = 0; i < program.ResetLaunches.Count; i++)
        {
            if (Rebind(alternative.ResetLaunches[i], program.ResetLaunches[i], buffers, arena) is not { } reset || !SameLaunch(reset, program.ResetLaunches[i]))
            {
                return null;
            }
        }

        var launches = new KernelLaunch[program.Launches.Count];
        Dictionary<KernelLaunch, int>? alternativeIndex = null;
        Dictionary<KernelLaunch, int>? programIndex = null;
        for (int i = 0; i < launches.Length; i++)
        {
            if (Rebind(alternative.Launches[i], program.Launches[i], buffers, arena) is not { } launch)
            {
                return null;
            }

            var after = alternative.Launches[i].StartsAfter;
            if (after.Count != program.Launches[i].StartsAfter.Count)
            {
                return null;
            }

            if (after.Count > 0)
            {
                // The ordering hints point at the alternative's own launches: take the rebound ones at the same places, which must also be
                // the places of the counterpart's hints.
                alternativeIndex ??= IndexOf(alternative.Launches);
                programIndex ??= IndexOf(program.Launches);
                var mapped = new KernelLaunch[after.Count];
                for (int a = 0; a < after.Count; a++)
                {
                    if (!alternativeIndex.TryGetValue(after[a], out int at) || at >= i
                        || !programIndex.TryGetValue(program.Launches[i].StartsAfter[a], out int mineAt) || mineAt != at)
                    {
                        return null;
                    }

                    mapped[a] = launches[at];
                }

                launch = new KernelLaunch
                {
                    Name = launch.Name, Variants = launch.Variants, Args = launch.Args, Reads = launch.Reads, Writes = launch.Writes,
                    WriteGroup = launch.WriteGroup, DisjointGroup = launch.DisjointGroup, Nodes = launch.Nodes, StartsAfter = mapped, Detached = launch.Detached,
                };
            }

            launches[i] = launch;
        }

        if (Same(launches, program.Launches) || known.Any(k => Same(launches, k)))
        {
            return null;
        }

        return launches;
    }

    private static bool SameBuffer(BufferDecl a, BufferDecl b)
        => a.Kind == b.Kind && a.Name == b.Name && a.Repack == b.Repack
           && a.RepackRowElements == b.RepackRowElements && SameWeight(a.Weight, b.Weight) && ReferenceEquals(a.State, b.State)
           && (a.InitialData is null ? b.InitialData is null : b.InitialData is not null && a.InitialData.AsSpan().SequenceEqual(b.InitialData));

    /// <summary>The same weight: derived weights (repacked, scaled) are new objects per lowering, made the same way from the same source.</summary>
    private static bool SameWeight(Models.WeightInfo? a, Models.WeightInfo? b)
        => ReferenceEquals(a, b) || (a is not null && b is not null && a.Name == b.Name && a.Type == b.Type && a.Shape.Equals(b.Shape)
                                     && a.Activations == b.Activations && a.ScaleRowBlock == b.ScaleRowBlock);

    private static bool SameRefs<TKey>(IReadOnlyDictionary<TKey, TensorRef> a, IReadOnlyDictionary<TKey, TensorRef> b, Dictionary<BufferDecl, BufferDecl> buffers)
    {
        if (a.Count != b.Count)
        {
            return false;
        }

        foreach (var (key, r) in a)
        {
            if (!b.TryGetValue(key, out var o) || !buffers.TryGetValue(o.Buffer, out var mapped) || mapped != r.Buffer || o.ByteOffset != r.ByteOffset
                || o.Type != r.Type || o.Symbol != r.Symbol || !o.Shape.AsSpan().SequenceEqual(r.Shape) || !o.Strides.AsSpan().SequenceEqual(r.Strides))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// <paramref name="launch"/> with its buffers replaced by the first lowering's, or null when it is not the same launch as
    /// <paramref name="counterpart"/> but for placement.
    /// </summary>
    private static KernelLaunch? Rebind(KernelLaunch launch, KernelLaunch counterpart, Dictionary<BufferDecl, BufferDecl> buffers, BufferDecl arena)
    {
        if (launch.Name != counterpart.Name || launch.Variants.Count != counterpart.Variants.Count || launch.Args.Count != counterpart.Args.Count
            || !launch.Nodes.SequenceEqual(counterpart.Nodes) || (launch.WriteGroup is null) != (counterpart.WriteGroup is null)
            || (launch.DisjointGroup is null) != (counterpart.DisjointGroup is null))
        {
            return null;
        }

        for (int v = 0; v < launch.Variants.Count; v++)
        {
            if (launch.Variants[v].Kernel.EntryPoint != counterpart.Variants[v].Kernel.EntryPoint)
            {
                return null;
            }
        }

        var args = new KernelArg[launch.Args.Count];
        for (int a = 0; a < args.Length; a++)
        {
            var arg = launch.Args[a];
            // Only arena pointers may move.
            if (arg is PointerArg p)
            {
                if (!buffers.TryGetValue(p.Buffer, out var mapped) || counterpart.Args[a] is not PointerArg q || q.Buffer != mapped
                    || (mapped != arena && q.ByteOffset != p.ByteOffset))
                {
                    return null;
                }

                args[a] = p with { Buffer = mapped };
            }
            else if (!arg.Equals(counterpart.Args[a]))
            {
                return null;
            }
            else
            {
                args[a] = arg;
            }
        }

        var reads = Ranges(launch.Reads, buffers);
        var writes = Ranges(launch.Writes, buffers);
        if (reads is null || writes is null)
        {
            return null;
        }

        return new KernelLaunch
        {
            Name = launch.Name,
            Variants = launch.Variants,
            Args = args,
            Reads = reads,
            Writes = writes,
            WriteGroup = launch.WriteGroup,
            DisjointGroup = launch.DisjointGroup,
            Nodes = counterpart.Nodes,
            Detached = launch.Detached,
        };
    }

    private static BufferRange[]? Ranges(IReadOnlyList<BufferRange> ranges, Dictionary<BufferDecl, BufferDecl> buffers)
    {
        var mapped = new BufferRange[ranges.Count];
        for (int i = 0; i < mapped.Length; i++)
        {
            if (!buffers.TryGetValue(ranges[i].Buffer, out var buffer))
            {
                return null;
            }

            mapped[i] = ranges[i] with { Buffer = buffer };
        }

        return mapped;
    }

    private static bool Same(IReadOnlyList<KernelLaunch> a, IReadOnlyList<KernelLaunch> b)
    {
        for (int i = 0; i < a.Count; i++)
        {
            if (!SameLaunch(a[i], b[i]))
            {
                return false;
            }
        }

        return true;
    }

    private static Dictionary<KernelLaunch, int> IndexOf(IReadOnlyList<KernelLaunch> launches)
    {
        var index = new Dictionary<KernelLaunch, int>(launches.Count, ReferenceEqualityComparer.Instance);
        for (int i = 0; i < launches.Count; i++)
        {
            index[launches[i]] = i;
        }

        return index;
    }

    private static bool SameLaunch(KernelLaunch a, KernelLaunch b)
        => a.Args.SequenceEqual(b.Args) && a.Reads.SequenceEqual(b.Reads) && a.Writes.SequenceEqual(b.Writes)
           && a.Variants.Select(v => v.Kernel.CacheKey).SequenceEqual(b.Variants.Select(v => v.Kernel.CacheKey));
}
