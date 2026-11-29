using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>Base class of all executable steps.</summary>
internal abstract class CpuOp
{
    public abstract string Name { get; }

    /// <summary>Shape details for the per-instance profile (<c>SHARPLIGHT_CPU_PROFILE=min</c>); empty by default.</summary>
    public virtual string Detail => string.Empty;

    /// <summary>
    /// Packed weights the step reads in full on every run (address, bytes), or (0, 0). The segment prefetches them during the
    /// steps before it (<see cref="CpuWeightPrefetch"/>, #306).
    /// </summary>
    public virtual (nint Address, long Bytes) StreamedWeights => default;

    public abstract void Run(RunParameters p);
    public virtual void Dispose()
    {
    }

    public override string ToString() => Name;
}
