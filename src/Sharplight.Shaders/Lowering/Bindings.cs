using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Binding of symbolic dimensions for one recorded execution. The symbol values must not change while it is in use: evaluated
/// expressions are memoized (recording evaluates the same count expressions for every launch argument and grid).
/// </summary>
internal sealed class Bindings(IReadOnlyDictionary<string, long> symbols)
{
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, long> _evaluated = new(StringComparer.Ordinal);

    /// <summary>
    /// The bound value of <paramref name="symbol"/>; an expression (<c>12*N</c>) is evaluated from the bindings of its symbols. An unbound
    /// <see cref="Models.WellKnown.RowInvariantStepSymbol"/> is 1 (the row-invariant form, as before #794), an unbound
    /// <see cref="Models.WellKnown.EmptyRunsStepSymbol"/> 1 (the runs table may hold empty runs), an unbound
    /// <see cref="Models.WellKnown.ShortRunsStepSymbol"/> 1 (some run may be short), an unbound <see cref="Models.WellKnown.ShortContextStepSymbol"/>
    /// 0 (rows may see more positions).
    /// </summary>
    /// <exception cref="KeyNotFoundException">The symbol is not bound.</exception>
    public long this[string symbol]
    {
        get
        {
            if (_evaluated.TryGetValue(symbol, out long cached))
            {
                return cached;
            }

            long v = SymbolicExpression.TryEvaluate(symbol, symbols, out var value) ? value
                : symbol is Models.WellKnown.RowInvariantStepSymbol or Models.WellKnown.EmptyRunsStepSymbol or Models.WellKnown.ShortRunsStepSymbol ? 1
                : symbol is Models.WellKnown.ShortContextStepSymbol ? 0
                : throw new KeyNotFoundException($"Symbol '{symbol}' not bound.");
            _evaluated[symbol] = v;
            return v;
        }
    }
    /// <summary>The bound value of <paramref name="symbol"/>, or <paramref name="fallback"/> when <paramref name="symbol"/> is null (a static dimension).</summary>
    public long Get(string? symbol, long fallback) => symbol is null ? fallback : this[symbol];
    /// <summary>All bound symbols and their values.</summary>
    public IReadOnlyDictionary<string, long> Values => symbols;
}
