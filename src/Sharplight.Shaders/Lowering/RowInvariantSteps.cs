using Sharplight.Models;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// One program for both kinds of step of a compile with row-invariant rows (<see cref="Runtime.CompileOptions.RowInvariantRows"/>, #794):
/// the row-invariant lowering's launches run when a step binds <see cref="WellKnown.RowInvariantStepSymbol"/> to 1 (speculative
/// verification) or leaves it unbound, the same segment lowered without row-invariant rows when it binds 0 (prompt chunks, plain decode
/// rows), so those equal a session's steps. Kernel variants are chosen by row count, and a prompt chunk of 2 .. k + 1 rows can't be told
/// from verification rows by its count (#536). The plain lowering is rebound to the row-invariant one's buffers: weights, constants and
/// states by identity, inputs and outputs by name (their refs must agree), the activation arena and the other arena-kind scratch buffers
/// by name with the larger size (one form runs per step); weights or scratch only the plain form has are added.
/// </summary>
internal static class RowInvariantSteps
{
    /// <summary>True when the step runs the row-invariant launches (<see cref="WellKnown.RowInvariantStepSymbol"/> 1 or unbound).</summary>
    public static bool Invariant(Bindings b) => b[WellKnown.RowInvariantStepSymbol] != 0;

    /// <summary>
    /// The program holding <paramref name="invariant"/>'s launches for row-invariant steps and <paramref name="plain"/>'s for the others,
    /// over <paramref name="invariant"/>'s buffers; null when the two lowerings are the same (nothing to choose) or <paramref name="plain"/>
    /// does not map onto <paramref name="invariant"/>'s buffers (inputs, outputs, states or runtime scalars differ).
    /// </summary>
    /// <param name="invariant">The lowering with row-invariant rows.</param>
    /// <param name="arena">Its activation arena.</param>
    /// <param name="plain">The same segment lowered without them.</param>
    /// <param name="plainArena">The plain lowering's arena.</param>
    public static KernelProgram? Merge(KernelProgram invariant, BufferDecl arena, KernelProgram plain, BufferDecl plainArena)
    {
        if (plain.ProducedSymbols.Count > 0 || plain.InputStatistics.Count > 0 || plain.ResetLaunches.Count != invariant.ResetLaunches.Count
            || !invariant.ScalarSlots.OrderBy(p => p.Key, StringComparer.Ordinal).SequenceEqual(plain.ScalarSlots.OrderBy(p => p.Key, StringComparer.Ordinal)))
        {
            return null;
        }

        var buffers = new List<BufferDecl>(invariant.Buffers);
        var map = new Dictionary<BufferDecl, BufferDecl>(ReferenceEqualityComparer.Instance) { [plain.RuntimeBuffer] = invariant.RuntimeBuffer };
        var added = new List<BufferDecl>();
        // Buffers holding values (all but weights and constants) map one to one: two plain buffers in one would alias.
        var taken = new HashSet<BufferDecl>(ReferenceEqualityComparer.Instance) { arena };
        int nextId = invariant.Buffers.Count == 0 ? 0 : invariant.Buffers.Max(b => b.Id) + 1;
        foreach (var b in plain.Buffers)
        {
            if (b == plain.RuntimeBuffer)
            {
                continue;
            }

            var match = b == plainArena ? arena : invariant.Buffers.FirstOrDefault(a => !taken.Contains(a) && Same(a, b));
            if (match is not null && match.Kind != BufferKind.Weight)
            {
                taken.Add(match);
            }

            if (match is null)
            {
                if (b.Kind is not (BufferKind.Weight or BufferKind.Activations))
                {
                    return null;
                }

                match = new BufferDecl
                {
                    Id = nextId++, Kind = b.Kind, Name = b.Name, Bytes = b.Bytes, Weight = b.Weight, State = b.State, InitialData = b.InitialData,
                    Repack = b.Repack, RepackRowElements = b.RepackRowElements,
                };
                buffers.Add(match);
                added.Add(match);
            }

            map[b] = match;
        }

        if (!SameRefs(invariant.InputRefs, plain.InputRefs, map) || !SameRefs(invariant.OutputRefs, plain.OutputRefs, map))
        {
            return null;
        }

        var rebound = new KernelLaunch[plain.Launches.Count];
        var plainIndex = new Dictionary<KernelLaunch, int>(plain.Launches.Count, ReferenceEqualityComparer.Instance);
        for (int i = 0; i < rebound.Length; i++)
        {
            var launch = plain.Launches[i];
            plainIndex[launch] = i;
            rebound[i] = new KernelLaunch
            {
                Name = launch.Name,
                Variants = launch.Variants,
                Args = [.. launch.Args.Select(a => a is PointerArg p ? p with { Buffer = map[p.Buffer] } : a)],
                Reads = [.. launch.Reads.Select(r => r with { Buffer = map[r.Buffer] })],
                Writes = [.. launch.Writes.Select(r => r with { Buffer = map[r.Buffer] })],
                WriteGroup = launch.WriteGroup,
                DisjointGroup = launch.DisjointGroup,
                Nodes = launch.Nodes,
                Detached = launch.Detached,
                StartsAfter = [.. launch.StartsAfter.Select(a => plainIndex.TryGetValue(a, out int at) ? rebound[at]
                    : throw new InvalidOperationException($"Launch '{launch.Name}' starts after a later one."))],
            };
        }

        if (added.Count == 0 && rebound.Length == invariant.Launches.Count && rebound.Zip(invariant.Launches).All(p => SameLaunch(p.First, p.Second)))
        {
            return null;
        }

        // The buffers both forms use hold the larger size (the plain arena or scratch may be the larger one).
        foreach (var (b, mapped) in map)
        {
            if (mapped.Kind == BufferKind.Activations && !added.Contains(mapped))
            {
                mapped.Bytes = Math.Max(mapped.Bytes, b.Bytes);
            }
        }

        var invariantLaunches = Gate(invariant.Launches, invariantStep: true);
        var plainLaunches = Gate(rebound, invariantStep: false);
        return new KernelProgram
        {
            Buffers = buffers,
            Launches = [.. invariantLaunches, .. plainLaunches],
            ResetLaunches = invariant.ResetLaunches,
            InputRefs = invariant.InputRefs,
            OutputRefs = invariant.OutputRefs,
            RuntimeBuffer = invariant.RuntimeBuffer,
            ScalarSlots = invariant.ScalarSlots,
            Symbols = [.. invariant.Symbols.Union(plain.Symbols, StringComparer.Ordinal), WellKnown.RowInvariantStepSymbol],
            ProducedSymbols = invariant.ProducedSymbols,
            InputStatistics = invariant.InputStatistics,
            InputStatisticsCollector = invariant.InputStatisticsCollector,
            PlainStepLaunches = plainLaunches.Length,
        };
    }

    /// <summary><paramref name="launches"/> with every variant also requiring the step kind; ordering hints point at the gated launches.</summary>
    private static KernelLaunch[] Gate(IReadOnlyList<KernelLaunch> launches, bool invariantStep)
    {
        var gated = new KernelLaunch[launches.Count];
        var index = new Dictionary<KernelLaunch, int>(launches.Count, ReferenceEqualityComparer.Instance);
        for (int i = 0; i < gated.Length; i++)
        {
            var launch = launches[i];
            index[launch] = i;
            gated[i] = new KernelLaunch
            {
                Name = launch.Name,
                Variants = [.. launch.Variants.Select(v => v with { When = b => Invariant(b) == invariantStep && v.When(b) })],
                Args = launch.Args,
                Reads = launch.Reads,
                Writes = launch.Writes,
                WriteGroup = launch.WriteGroup,
                DisjointGroup = launch.DisjointGroup,
                Nodes = launch.Nodes,
                Detached = launch.Detached,
                StartsAfter = [.. launch.StartsAfter.Select(a => gated[index[a]])],
            };
        }

        return gated;
    }

    /// <summary>
    /// The same buffer in both lowerings: a weight or constant made the same way from the same source (derived weights are new objects per
    /// lowering), a state by its definition, an input, output or arena-kind scratch buffer by name.
    /// </summary>
    private static bool Same(BufferDecl a, BufferDecl b)
    {
        if (a.Kind != b.Kind || a.Name != b.Name)
        {
            return false;
        }

        return a.Kind switch
        {
            BufferKind.Weight => a.Repack == b.Repack && a.RepackRowElements == b.RepackRowElements && a.Bytes == b.Bytes && SameWeight(a.Weight, b.Weight)
                                 && (a.InitialData is null ? b.InitialData is null : b.InitialData is not null && a.InitialData.AsSpan().SequenceEqual(b.InitialData)),
            BufferKind.State => ReferenceEquals(a.State, b.State),
            BufferKind.Input or BufferKind.Output => a.Bytes == b.Bytes,
            _ => true,
        };
    }

    private static bool SameWeight(WeightInfo? a, WeightInfo? b)
        => ReferenceEquals(a, b) || (a is not null && b is not null && a.Name == b.Name && a.Type == b.Type && a.Shape.Equals(b.Shape)
                                     && a.Activations == b.Activations && a.ScaleRowBlock == b.ScaleRowBlock);

    private static bool SameRefs<TKey>(IReadOnlyDictionary<TKey, TensorRef> a, IReadOnlyDictionary<TKey, TensorRef> b, Dictionary<BufferDecl, BufferDecl> map)
    {
        if (a.Count != b.Count)
        {
            return false;
        }

        foreach (var (key, r) in a)
        {
            if (!b.TryGetValue(key, out var o) || map[o.Buffer] != r.Buffer || o.ByteOffset != r.ByteOffset || o.Type != r.Type || o.Symbol != r.Symbol
                || !o.Shape.AsSpan().SequenceEqual(r.Shape) || !o.Strides.AsSpan().SequenceEqual(r.Strides))
            {
                return false;
            }
        }

        return true;
    }

    private static bool SameLaunch(KernelLaunch a, KernelLaunch b)
        => a.Name == b.Name && a.Args.SequenceEqual(b.Args) && a.Reads.SequenceEqual(b.Reads) && a.Writes.SequenceEqual(b.Writes)
           && a.Variants.Select(v => v.Kernel.CacheKey).SequenceEqual(b.Variants.Select(v => v.Kernel.CacheKey));
}
