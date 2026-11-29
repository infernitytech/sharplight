namespace Sharplight.Cpu;

/// <summary>
/// The vector operations of one <see cref="IntGemm"/> tier: an int32 vector <typeparamref name="TI"/> holds one column per lane
/// (each lane the sum of 4 code · activation products), a float vector <typeparamref name="TF"/> the matching output columns.
/// Implemented by structs so the generic kernel is compiled once per tier with every call inlined.
/// </summary>
/// <typeparam name="TI">The int32 accumulator vector.</typeparam>
/// <typeparam name="TF">The float accumulator vector of the same lane count.</typeparam>
internal unsafe interface IIntGemmOps<TI, TF>
    where TI : struct
    where TF : struct
{
    /// <summary>Columns (int32 lanes) per vector.</summary>
    public static abstract int Lanes { get; }

    /// <summary>A zero int32 accumulator.</summary>
    public static abstract TI Zero { get; }

    /// <summary>
    /// <paramref name="acc"/> plus, per lane j, the sum over 4 bytes of the packed weight codes <paramref name="b"/> (4 per lane) times the
    /// 4 activation values packed in <paramref name="x"/>. <paramref name="signs"/> holds a sign per code (-1 where u &lt; 128, else +1) for tiers that
    /// multiply |w| · sign(q, w) (codes up to 255 without VNNI); then <paramref name="b"/> holds |u - 128|.
    /// </summary>
    public static abstract TI Dot(TI acc, byte* b, byte* signs, int x);

    /// <summary><paramref name="acc"/> + float(<paramref name="sums"/>) · <paramref name="scale"/> · <paramref name="dx"/>.</summary>
    public static abstract TF Scale(TI sums, TF scale, float dx, TF acc);

    /// <summary><paramref name="acc"/> + <paramref name="offset"/> · <paramref name="sum"/>.</summary>
    public static abstract TF Offset(TF offset, float sum, TF acc);

    /// <summary>Loads <see cref="Lanes"/> floats.</summary>
    public static abstract TF Load(float* p);

    /// <summary>Stores <see cref="Lanes"/> floats.</summary>
    public static abstract void Store(float* p, TF v);
}
