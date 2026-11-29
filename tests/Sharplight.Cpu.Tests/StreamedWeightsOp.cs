using Sharplight.Runtime;

namespace Sharplight.Cpu.Tests;

/// <summary>A step that only declares packed weights (<see cref="CpuOp.StreamedWeights"/>) for <see cref="CpuWeightPrefetchTests"/>.</summary>
internal sealed class StreamedWeightsOp(nint address, long bytes) : CpuOp
{
    public override string Name => "StreamedWeights";

    public override (nint Address, long Bytes) StreamedWeights => (address, bytes);

    public override void Run(RunParameters p)
    {
    }
}
