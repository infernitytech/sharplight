namespace Sharplight.Cpu;

/// <summary>A run's snapshots of <see cref="StateSnapshotTable"/>: after its first <see cref="K1"/> rows (0: none) and <see cref="K2"/> rows (0: none).</summary>
internal readonly record struct RunSnapshots(int K1, long Row1, int K2, long Row2)
{
    /// <summary>The state row a snapshot after the run's first <paramref name="rows"/> rows goes to, or -1 when none ends there.</summary>
    public long RowAfter(long rows) => K1 > 0 && rows == K1 ? Row1 : K2 > 0 && rows == K2 ? Row2 : -1;
}
