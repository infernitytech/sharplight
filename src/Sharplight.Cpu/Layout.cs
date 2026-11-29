namespace Sharplight.Cpu;

/// <summary>Short layout descriptions of operands for the per-instance profile (<see cref="CpuOp.Detail"/>).</summary>
internal static class Layout
{
    /// <summary>The dims joined by 'x' and a layout tag: "cl" (channels-last), "d" (dense) or the strides.</summary>
    public static string Describe(TRef r)
    {
        string dims = string.Join("x", r.Dims);
        if (r.Rank == 4 && ChannelsLast.IsView(r))
        {
            return dims + (ChannelsLast.Is(r) ? " cl" : " clv");
        }

        return dims + (r.Strides.AsSpan().SequenceEqual(TRef.RowMajor(r.Dims)) ? " d" : $" s{string.Join(",", r.Strides)}");
    }
}
