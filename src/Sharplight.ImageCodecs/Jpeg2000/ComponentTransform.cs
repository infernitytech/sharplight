namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Inverse multiple component transforms (T.800 Annex G) with OpenJPEG's ICT coefficients.</summary>
internal static class ComponentTransform
{
    private const float RedFromCr = 1.402f;
    private const float GreenFromCb = 0.34413f;
    private const float GreenFromCr = 0.71414f;
    private const float BlueFromCb = 1.772f;

    /// <summary>Inverse reversible component transform (RCT) in place.</summary>
    public static void InverseReversible(int[] y, int[] cb, int[] cr)
    {
        for (int i = 0; i < y.Length; i++)
        {
            int green = y[i] - ((cb[i] + cr[i]) >> 2);
            int red = cr[i] + green;
            int blue = cb[i] + green;
            y[i] = red;
            cb[i] = green;
            cr[i] = blue;
        }
    }

    /// <summary>Inverse irreversible component transform (ICT) in place, in single precision.</summary>
    public static void InverseIrreversible(float[] y, float[] cb, float[] cr)
    {
        for (int i = 0; i < y.Length; i++)
        {
            float luma = y[i];
            float blueDifference = cb[i];
            float redDifference = cr[i];
            float red = luma + (redDifference * RedFromCr);
            float green = luma - (blueDifference * GreenFromCb) - (redDifference * GreenFromCr);
            float blue = luma + (blueDifference * BlueFromCb);
            y[i] = red;
            cb[i] = green;
            cr[i] = blue;
        }
    }
}
