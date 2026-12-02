namespace Sharplight.Models;

internal sealed class SliceWeightSource(IWeightSource parent, long offset, long length) : IWeightSource
{
    /// <summary>The source this is a slice of.</summary>
    public IWeightSource Parent => parent;

    public long ByteLength => length;
    public void Read(long off, Span<byte> destination) => parent.Read(offset + off, destination);
    public void Materialize() => parent.Materialize();
    public nint TryGetPointer() => parent.TryGetPointer() is var p && p != 0 ? p + (nint)offset : 0;
}
