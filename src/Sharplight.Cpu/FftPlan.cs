using System.Numerics;
using System.Runtime.CompilerServices;

namespace Sharplight.Cpu;

/// <summary>
/// Complex FFT of one fixed length in double precision. Lengths whose prime factors are all at most <see cref="MaxRadix"/> (powers of
/// two, Whisper's 400 = 2^4 · 5^2, 320, 1280, 1920, ...) run a self-sorting mixed-radix Stockham transform (radix-4, 2, 3, 5 butterflies and
/// a generic one for 7 .. <see cref="MaxRadix"/>); lengths with a larger prime factor take Bluestein's chirp-z algorithm (three Stockham
/// transforms of a power-of-two size ≥ 2L - 1). Immutable after construction; <see cref="Transform"/> is thread safe when every thread
/// passes its own scratch.
/// </summary>
internal sealed class FftPlan
{
    /// <summary>The largest prime factor the mixed-radix path takes directly.</summary>
    public const int MaxRadix = 13;

    private readonly int _length;
    private readonly Stockham? _direct;          // mixed-radix plan of _length
    private readonly Stockham? _blue;            // Bluestein: power-of-two plan of _size
    private readonly int _size;                  // Bluestein transform size
    private readonly Complex[]? _chirp;          // Bluestein: e^{-πi k²/L}
    private readonly Complex[]? _chirpSpectrum;  // FFT of the conjugate chirp, wrapped to _size, divided by _size

    public FftPlan(int length)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
        _length = length;
        if (Stockham.TryFactor(length, out var factors))
        {
            _direct = new Stockham(length, factors);
            return;
        }

        _size = (int)BitOperations.RoundUpToPowerOf2((uint)((2 * length) - 1));
        Stockham.TryFactor(_size, out var sizeFactors);
        _blue = new Stockham(_size, sizeFactors);
        _chirp = new Complex[length];
        var b = new Complex[_size];
        for (int k = 0; k < length; k++)
        {
            // k² mod 2L keeps the angle exact for long transforms.
            long k2 = (long)k * k % (2L * length);
            _chirp[k] = Complex.FromPolarCoordinates(1, -Math.PI * k2 / length);
            b[k] = Complex.Conjugate(_chirp[k]);
            if (k > 0)
            {
                b[_size - k] = b[k];
            }
        }

        _blue.Forward(b, new Complex[_size]);
        for (int k = 0; k < _size; k++)
        {
            b[k] /= _size;
        }

        _chirpSpectrum = b;
    }

    /// <summary>True when the length runs the mixed-radix path (no Bluestein).</summary>
    public bool IsMixedRadix => _direct is not null;

    /// <summary>Scratch elements <see cref="Transform"/> needs.</summary>
    public int ScratchLength => _direct is not null ? _length : 2 * _size;

    /// <summary>In-place unnormalized transform of <paramref name="data"/> (length L): sign -1 forward, +1 with <paramref name="inverse"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Transform(Span<Complex> data, bool inverse, Span<Complex> scratch)
    {
        data = data[.._length];

        // An inverse transform is the conjugate of the forward transform of the conjugate.
        if (_direct is not null)
        {
            if (inverse)
            {
                Conjugate(data);
            }

            _direct.Forward(data, scratch[.._length]);
            if (inverse)
            {
                Conjugate(data);
            }

            return;
        }

        var a = scratch[.._size];
        var work = scratch.Slice(_size, _size);
        var chirp = _chirp!;
        for (int k = 0; k < _length; k++)
        {
            var v = inverse ? Complex.Conjugate(data[k]) : data[k];
            a[k] = Mul(v, chirp[k]);
        }

        a[_length..].Clear();
        _blue!.Forward(a, work);

        // Inverse of the product by conjugating around a forward transform (the 1 / size is folded into the chirp spectrum).
        var spectrum = _chirpSpectrum!;
        for (int k = 0; k < _size; k++)
        {
            a[k] = Complex.Conjugate(Mul(a[k], spectrum[k]));
        }

        _blue.Forward(a, work);
        for (int k = 0; k < _length; k++)
        {
            var v = Mul(Complex.Conjugate(a[k]), chirp[k]);
            data[k] = inverse ? Complex.Conjugate(v) : v;
        }
    }

    /// <summary>
    /// The plain complex product (ac − bd, ad + bc). <see cref="Complex"/>'s operator is a generic method in .NET 11 (<c>Complex&lt;double&gt;</c>,
    /// with infinity / NaN recovery) that the kernels never inline: every twiddle product was a call, into tier-0 code for the first few
    /// dozen transforms of a process (#884, benchmarks §301.2: Whisper's 30 s graph log-mel 29 → 13 ms). Twiddles are finite.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Complex Mul(Complex a, Complex b)
        => new((a.Real * b.Real) - (a.Imaginary * b.Imaginary), (a.Real * b.Imaginary) + (a.Imaginary * b.Real));

    private static void Conjugate(Span<Complex> data)
    {
        for (int k = 0; k < data.Length; k++)
        {
            data[k] = new Complex(data[k].Real, -data[k].Imaginary);
        }
    }

    /// <summary>
    /// Forward self-sorting Stockham transform (decimation in frequency) of one length factored into radices 2 .. <see cref="MaxRadix"/>:
    /// pass with radix p at sub-length n (stride s, m = n / p) maps x[k + s(q + m j)] to y[k + s(p q + r)] = W_n^{q r} Σ_j x_j W_p^{j r}.
    /// </summary>
    private sealed class Stockham
    {
        private readonly int _n;
        private readonly int[] _factors;
        private readonly Complex[] _w;   // e^{-2πi k / N}, k < N

        public Stockham(int n, int[] factors)
        {
            _n = n;
            _factors = factors;
            _w = new Complex[n];
            for (int k = 0; k < n; k++)
            {
                _w[k] = Complex.FromPolarCoordinates(1, -2 * Math.PI * k / n);
            }
        }

        /// <summary>Factors <paramref name="n"/> into radix-4 passes first, then 2, 3, 5 and the other primes up to MaxRadix.</summary>
        public static bool TryFactor(int n, out int[] factors)
        {
            var list = new List<int>();
            int rest = n;
            while (rest % 4 == 0)
            {
                list.Add(4);
                rest /= 4;
            }

            for (int p = 2; p <= MaxRadix && rest > 1; p++)
            {
                while (rest % p == 0)
                {
                    list.Add(p);
                    rest /= p;
                }
            }

            factors = [.. list];
            return rest == 1;
        }

        /// <summary>In-place forward transform of <paramref name="data"/>; <paramref name="work"/> has N elements.</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Forward(Span<Complex> data, Span<Complex> work)
        {
            if (_n == 1)
            {
                return;
            }

            Span<Complex> x = data;
            Span<Complex> y = work;
            int n = _n;
            int s = 1;
            foreach (int p in _factors)
            {
                int m = n / p;
                int step = _n / n; // W_n^e = _w[e · step]
                switch (p)
                {
                    case 2: Radix2(x, y, m, s, step); break;
                    case 3: Radix3(x, y, m, s, step); break;
                    case 4: Radix4(x, y, m, s, step); break;
                    case 5: Radix5(x, y, m, s, step); break;
                    default: RadixGeneric(x, y, p, m, s, step); break;
                }

                n = m;
                s *= p;
                var t = x;
                x = y;
                y = t;
            }

            if (_factors.Length % 2 == 1)
            {
                x.CopyTo(data);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Radix2(ReadOnlySpan<Complex> x, Span<Complex> y, int m, int s, int step)
        {
            for (int q = 0; q < m; q++)
            {
                var w1 = _w[q * step];
                int i0 = s * q, o0 = s * 2 * q;
                for (int k = 0; k < s; k++)
                {
                    var a = x[i0 + k];
                    var b = x[i0 + (s * m) + k];
                    y[o0 + k] = a + b;
                    y[o0 + s + k] = Mul(a - b, w1);
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Radix3(ReadOnlySpan<Complex> x, Span<Complex> y, int m, int s, int step)
        {
            const double c = -0.5;
            const double d = -0.86602540378443864676; // -sin(2π/3)
            int sm = s * m;
            for (int q = 0; q < m; q++)
            {
                var w1 = _w[q * step];
                var w2 = _w[2 * q * step];
                int i0 = s * q, o0 = s * 3 * q;
                for (int k = 0; k < s; k++)
                {
                    var a0 = x[i0 + k];
                    var a1 = x[i0 + sm + k];
                    var a2 = x[i0 + (2 * sm) + k];
                    var t1 = a1 + a2;
                    var t2 = a1 - a2;
                    var u = a0 + (c * t1);
                    var v = new Complex(-d * t2.Imaginary, d * t2.Real); // i · d · t2
                    y[o0 + k] = a0 + t1;
                    y[o0 + s + k] = Mul(u + v, w1);
                    y[o0 + (2 * s) + k] = Mul(u - v, w2);
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Radix4(ReadOnlySpan<Complex> x, Span<Complex> y, int m, int s, int step)
        {
            int sm = s * m;
            for (int q = 0; q < m; q++)
            {
                var w1 = _w[q * step];
                var w2 = _w[2 * q * step];
                var w3 = _w[3 * q * step];
                int i0 = s * q, o0 = s * 4 * q;
                for (int k = 0; k < s; k++)
                {
                    var a0 = x[i0 + k];
                    var a1 = x[i0 + sm + k];
                    var a2 = x[i0 + (2 * sm) + k];
                    var a3 = x[i0 + (3 * sm) + k];
                    var t0 = a0 + a2;
                    var t1 = a0 - a2;
                    var t2 = a1 + a3;
                    var d = a1 - a3;
                    var t3 = new Complex(d.Imaginary, -d.Real); // -i · (a1 - a3)
                    y[o0 + k] = t0 + t2;
                    y[o0 + s + k] = Mul(t1 + t3, w1);
                    y[o0 + (2 * s) + k] = Mul(t0 - t2, w2);
                    y[o0 + (3 * s) + k] = Mul(t1 - t3, w3);
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Radix5(ReadOnlySpan<Complex> x, Span<Complex> y, int m, int s, int step)
        {
            const double c1 = 0.30901699437494742410;   // cos(2π/5)
            const double c2 = -0.80901699437494742410;  // cos(4π/5)
            const double s1 = 0.95105651629515357212;   // sin(2π/5)
            const double s2 = 0.58778525229247312917;   // sin(4π/5)
            int sm = s * m;
            for (int q = 0; q < m; q++)
            {
                var w1 = _w[q * step];
                var w2 = _w[2 * q * step];
                var w3 = _w[3 * q * step];
                var w4 = _w[4 * q * step];
                int i0 = s * q, o0 = s * 5 * q;
                for (int k = 0; k < s; k++)
                {
                    var a0 = x[i0 + k];
                    var a1 = x[i0 + sm + k];
                    var a2 = x[i0 + (2 * sm) + k];
                    var a3 = x[i0 + (3 * sm) + k];
                    var a4 = x[i0 + (4 * sm) + k];
                    var b1 = a1 + a4;
                    var b2 = a2 + a3;
                    var d1 = a1 - a4;
                    var d2 = a2 - a3;
                    var u1 = a0 + (c1 * b1) + (c2 * b2);
                    var u2 = a0 + (c2 * b1) + (c1 * b2);

                    // X_r = u ∓ i (s · d): forward sign e^{-iθ} gives -i sin θ for the d terms.
                    var e1 = (s1 * d1) + (s2 * d2);
                    var e2 = (s2 * d1) - (s1 * d2);
                    var v1 = new Complex(e1.Imaginary, -e1.Real); // -i · e1
                    var v2 = new Complex(e2.Imaginary, -e2.Real); // -i · e2
                    y[o0 + k] = a0 + b1 + b2;
                    y[o0 + s + k] = Mul(u1 + v1, w1);
                    y[o0 + (2 * s) + k] = Mul(u2 + v2, w2);
                    y[o0 + (3 * s) + k] = Mul(u2 - v2, w3);
                    y[o0 + (4 * s) + k] = Mul(u1 - v1, w4);
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void RadixGeneric(ReadOnlySpan<Complex> x, Span<Complex> y, int p, int m, int s, int step)
        {
            // W_p^e = W_N^(e · N / p).
            int pStep = _n / p;
            Span<Complex> a = stackalloc Complex[MaxRadix];
            int sm = s * m;
            for (int q = 0; q < m; q++)
            {
                int i0 = s * q, o0 = s * p * q;
                for (int k = 0; k < s; k++)
                {
                    for (int j = 0; j < p; j++)
                    {
                        a[j] = x[i0 + (j * sm) + k];
                    }

                    for (int r = 0; r < p; r++)
                    {
                        var sum = a[0];
                        for (int j = 1; j < p; j++)
                        {
                            sum += Mul(a[j], _w[j * r % p * pStep]);
                        }

                        y[o0 + (r * s) + k] = r == 0 ? sum : Mul(sum, _w[q * r * step]);
                    }
                }
            }
        }
    }
}
