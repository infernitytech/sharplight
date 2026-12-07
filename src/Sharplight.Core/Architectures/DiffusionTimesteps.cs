using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>Timestep embedding pieces shared by the diffusion transformer graph builders.</summary>
internal static class DiffusionTimesteps
{
    extension(GraphBuilder b)
    {
        /// <summary>
        /// The sinusoidal embedding of <paramref name="values"/> [1] into <paramref name="channels"/> channels, cosines first, frequencies
        /// 10000^(−i / half) (diffusers' <c>Timesteps(channels, flip_sin_to_cos=True, downscale_freq_shift=0)</c>); the frequency table is the
        /// constant <paramref name="name"/>.
        /// </summary>
        public Value Sinusoids(Value values, string name, int channels)
        {
            int half = channels / 2;
            var frequencies = new float[half];
            for (int i = 0; i < half; i++)
            {
                frequencies[i] = (float)Math.Exp(-Math.Log(10000) * i / half);
            }

            var table = b.Constant(name, DataType.F32, new Shape(1, half), MemoryMarshal.AsBytes(frequencies.AsSpan()).ToArray());
            var arguments = b.Mul(b.Reshape(values, 1, 1), table);
            return b.Concat(1, b.Unary("Cos", arguments), b.Unary("Sin", arguments));
        }
    }
}
