namespace Sharplight.Bench.GraphStats;

/// <summary>The statistics of a model's graphs after one import (optimizer off or on).</summary>
internal sealed class PhaseStats
{
    /// <summary>Graphs measured (1 for ONNX).</summary>
    public int Graphs { get; set; }

    /// <summary>Nodes over all measured graphs.</summary>
    public int Nodes { get; set; }

    /// <summary>Node count by IR op name.</summary>
    public Dictionary<string, int> Ops { get; set; } = [];

    /// <summary>Compiled steps (kernels) per inference over all graphs; null when not compiled (see <see cref="KernelNote"/>).</summary>
    public int? Kernels { get; set; }

    /// <summary>Compiled segments over all graphs.</summary>
    public int? Segments { get; set; }

    /// <summary>Compiled steps by CPU op type.</summary>
    public Dictionary<string, int> KernelKinds { get; set; } = [];

    /// <summary>Median CPU time of one inference in milliseconds over the measured graphs (<c>--time</c>), or null when not timed.</summary>
    public double? CpuMs { get; set; }

    /// <summary>Why <see cref="Kernels"/> is null.</summary>
    public string? KernelNote { get; set; }
}
