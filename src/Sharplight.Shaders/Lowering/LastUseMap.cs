using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Root → index of the last unit using it (<see cref="GraphLowerer"/>), with the roots whose last use is a given unit at hand
/// (<see cref="EndingAt"/>, #1952): the lowerer asks that after every unit, and a scan of every root each time made lowering quadratic in the
/// units. Entries are never removed, like the dictionary it replaces.
/// </summary>
internal sealed class LastUseMap
{
    private readonly Dictionary<Value, (int Unit, int Order)> _last = [];
    private readonly Dictionary<int, List<Value>> _byUnit = [];

    /// <summary>The last use of <paramref name="root"/>; setting it records the root under the new unit.</summary>
    /// <param name="root">The root.</param>
    /// <exception cref="KeyNotFoundException">Get: the root has no entry.</exception>
    public int this[Value root]
    {
        get => _last[root].Unit;
        set
        {
            if (_last.TryGetValue(root, out var entry))
            {
                if (entry.Unit == value)
                {
                    return;
                }

                _last[root] = (value, entry.Order);
            }
            else
            {
                _last[root] = (value, _last.Count);
            }

            if (!_byUnit.TryGetValue(value, out var roots))
            {
                _byUnit[value] = roots = [];
            }

            roots.Add(root);
        }
    }

    /// <summary>Sets the last use of <paramref name="root"/> unless it has one.</summary>
    /// <param name="root">The root.</param>
    /// <param name="unit">The unit.</param>
    /// <returns>True when it was added.</returns>
    public bool TryAdd(Value root, int unit)
    {
        if (_last.ContainsKey(root))
        {
            return false;
        }

        this[root] = unit;
        return true;
    }

    /// <summary>The last use of <paramref name="root"/>, when it has one.</summary>
    /// <param name="root">The root.</param>
    /// <param name="unit">Its last use.</param>
    /// <returns>True when the root has an entry.</returns>
    public bool TryGetValue(Value root, out int unit)
    {
        bool found = _last.TryGetValue(root, out var entry);
        unit = entry.Unit;
        return found;
    }

    /// <summary>The last use of <paramref name="root"/>, or <paramref name="fallback"/>.</summary>
    /// <param name="root">The root.</param>
    /// <param name="fallback">The value without an entry.</param>
    public int GetValueOrDefault(Value root, int fallback = 0) => _last.TryGetValue(root, out var entry) ? entry.Unit : fallback;

    /// <summary>The roots whose last use is <paramref name="unit"/>, in the order their entries were first added.</summary>
    /// <param name="unit">The unit.</param>
    public List<Value> EndingAt(int unit)
    {
        if (!_byUnit.TryGetValue(unit, out var roots))
        {
            return [];
        }

        var result = new List<Value>(roots.Count);
        foreach (var root in roots)
        {
            // A root moved to another unit since, or listed twice (moved away and back), counts once, where it is now.
            if (_last[root].Unit == unit && !result.Contains(root))
            {
                result.Add(root);
            }
        }

        result.Sort((a, b) => _last[a].Order.CompareTo(_last[b].Order));
        return result;
    }
}
