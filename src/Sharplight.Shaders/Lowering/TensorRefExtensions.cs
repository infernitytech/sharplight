namespace Sharplight.Shaders.Lowering;

/// <summary>Helpers over <see cref="TensorRef"/>.</summary>
internal static class TensorRefExtensions
{
    extension(TensorRef r)
    {
        /// <summary>Bytes of the tensor actually used under the given symbol bindings.</summary>
        /// <param name="b">The symbol bindings.</param>
        /// <returns>The byte count, clamped to the bound of a symbolic outermost axis.</returns>
        public long UsedBytes(Bindings b)
        {
            long elems = r.MaxElements;
            if (r.Symbol is not null && r.Shape.Length > 0 && r.Shape[0] > 0)
            {
                elems = elems / r.Shape[0] * Math.Min(r.Shape[0], b[r.Symbol]);
            }

            return r.Type.ByteSize(elems);
        }
    }
}
