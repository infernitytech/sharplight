namespace Sharplight.Cpu;

/// <summary>
/// A float vector of a fixed width, so one kernel can be written once and instantiated for 256-bit and 512-bit vectors
/// (the JIT specializes generic code over these structs and inlines every member).
/// </summary>
internal unsafe interface IFloatLanes<TSelf>
    where TSelf : struct, IFloatLanes<TSelf>
{
    /// <summary>Number of float lanes.</summary>
    public static abstract int Count { get; }

    /// <summary>All lanes zero.</summary>
    public static abstract TSelf Zero { get; }

    /// <summary>All lanes <paramref name="value"/>.</summary>
    public static abstract TSelf Broadcast(float value);

    /// <summary>Loads <see cref="Count"/> floats.</summary>
    public static abstract TSelf Load(float* p);

    /// <summary>Stores <see cref="Count"/> floats.</summary>
    public static abstract void Store(TSelf v, float* p);

    /// <summary>a * b + c.</summary>
    public static abstract TSelf Fma(TSelf a, TSelf b, TSelf c);

    /// <summary>
    /// a * *b + c with *b broadcast to every lane. Use this rather than <c>Fma(a, Broadcast(*b), c)</c> in hot loops: the JIT folds the
    /// broadcast into the multiply-add only when it sees the load directly (<c>vfmadd231ps zmm, zmm, [mem]{1to16}</c> on AVX-512), while
    /// the struct from <see cref="Broadcast"/> costs a separate <c>vbroadcastss</c> per multiply-add (#305).
    /// </summary>
    public static abstract TSelf FmaBroadcast(TSelf a, float* b, TSelf c);

    /// <summary>a * b.</summary>
    public static abstract TSelf Multiply(TSelf a, TSelf b);

    /// <summary>a + b.</summary>
    public static abstract TSelf Add(TSelf a, TSelf b);

    /// <summary>a - b.</summary>
    public static abstract TSelf Subtract(TSelf a, TSelf b);

    /// <summary>Lane-wise maximum.</summary>
    public static abstract TSelf Max(TSelf a, TSelf b);

    /// <summary>
    /// Lane-wise maximum in the platform's native form (one <c>maxps</c> on x86: <paramref name="b"/> where either lane is NaN, either
    /// zero for ±0), which is several instructions cheaper than the IEEE <see cref="Max"/>.
    /// </summary>
    public static abstract TSelf MaxNative(TSelf a, TSelf b);

    /// <summary>Lane-wise minimum.</summary>
    public static abstract TSelf Min(TSelf a, TSelf b);

    /// <summary>
    /// <c>min(max(v, lo), hi)</c> with the clip <typeparamref name="TClip"/> that <see cref="VectorClip.Choose(float, float)"/> picked for the
    /// bounds (#1941): the native x86 <c>vmaxps</c> / <c>vminps</c> where they are bit-identical to IEEE, the IEEE operations otherwise.
    /// </summary>
    public static abstract TSelf Clip<TClip>(TSelf v, TSelf lo, TSelf hi)
        where TClip : struct, IVectorClip;

    /// <summary>Lane-wise e^x.</summary>
    public static abstract TSelf Exp(TSelf x);

    /// <summary>Lane-wise e^x for x &lt;= 0 or -∞ (cheaper and slightly less accurate than <see cref="Exp"/>; see <see cref="VectorExp"/>).</summary>
    public static abstract TSelf ExpNonPositive(TSelf x);

    /// <summary>Lanes equal to negative infinity become zero.</summary>
    public static abstract TSelf ZeroIfNegativeInfinity(TSelf v);

    /// <summary>Keeps lane r of <paramref name="v"/> when <paramref name="first"/>[r] &lt;= <paramref name="j"/> &lt; <paramref name="end"/>[r], else negative infinity.</summary>
    public static abstract TSelf KeepInRange(TSelf v, int j, int* first, int* end);
}
