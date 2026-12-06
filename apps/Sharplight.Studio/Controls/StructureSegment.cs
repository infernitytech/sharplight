using Avalonia;

namespace Sharplight.Studio.Controls;

/// <summary>A projected bond of the Cα trace (<see cref="StructureProjection.Project"/>): residue <see cref="Index"/> to the next one, on the screen.</summary>
/// <param name="Index">The 0-based first residue (the segment ends at residue <c>Index + 1</c>).</param>
/// <param name="Start">The first residue on the screen.</param>
/// <param name="End">The second residue on the screen.</param>
/// <param name="Depth">The mean depth of the two residues after the rotation, in Å (larger is nearer the viewer).</param>
internal readonly record struct StructureSegment(int Index, Point Start, Point End, double Depth);
