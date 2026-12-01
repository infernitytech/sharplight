namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Which freshly freed arena bytes a new writer avoids (<see cref="ActivationAllocator"/>): bytes whose old accesses the writer is not
/// already ordered after add a write-after-read edge. The rules differ in what counts as ordered. Placement never changes outputs, only
/// the launches' order constraints, and no rule is fastest on every model (#605, benchmarks §279), so CUDA lowers the others too and keeps
/// the fastest per segment by measurement (#608, §280).
/// </summary>
internal enum ArenaPlacementRule
{
    /// <summary>Accesses by ancestors of the writer are ordered (#595, §272; the default).</summary>
    Ancestors,

    /// <summary>Every access within the fresh levels counts (#589, §271; <c>SHARPLIGHT_ARENA_FRESH_ANCESTORS=0</c>).</summary>
    Levels,

    /// <summary>Only accesses by the writer's direct producers are ordered (#597, §275).</summary>
    DirectInputs,
}
