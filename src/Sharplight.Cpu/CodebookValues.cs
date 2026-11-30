using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>The <see cref="ICodebookValues"/> element types.</summary>
internal static unsafe class CodebookValues
{
    /// <summary>
    /// f16 bits moved to their f32 positions without rebiasing the exponent: the values times 2^-<see cref="Bias"/>, exactly (f16
    /// subnormals become f32 subnormals). The caller scales the activations instead (<see cref="CodebookKernels.ScaleActivations"/>), which
    /// saves a multiplication per vector. Inf / NaN entries are not represented.
    /// </summary>
    internal readonly struct Half : ICodebookValues
    {
        /// <summary>log2 of the factor the loaded values lack.</summary>
        public const int Bias = 112;

        /// <summary>2^<see cref="Bias"/>.</summary>
        public static float Scale
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => 5.192296858534828e33f;
        }

        private const int Keep = unchecked((int)0x8FFFFFFF);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Load512(byte* a, byte* b)
        {
            var bits = Avx512F.ConvertToVector512Int32(Vector256.Create(Vector128.Load((short*)a), Vector128.Load((short*)b)));
            return (Vector512.ShiftLeft(bits, 13) & Vector512.Create(Keep)).AsSingle();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Load256(byte* a) =>
            (Vector256.ShiftLeft(Avx2.ConvertToVector256Int32((short*)a), 13) & Vector256.Create(Keep)).AsSingle();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static (Vector128<float> Lower, Vector128<float> Upper) Load128(byte* a)
        {
            var v = Vector128.Load((short*)a);
            var keep = Vector128.Create(Keep);
            return ((Vector128.ShiftLeft(Vector128.WidenLower(v), 13) & keep).AsSingle(), (Vector128.ShiftLeft(Vector128.WidenUpper(v), 13) & keep).AsSingle());
        }
    }

    /// <summary>bf16.</summary>
    internal readonly struct BFloat : ICodebookValues
    {
        public static float Scale
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => 1;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Load512(byte* a, byte* b) =>
            Vector512.ShiftLeft(Avx512F.ConvertToVector512Int32(Vector256.Create(Vector128.Load((short*)a), Vector128.Load((short*)b))), 16).AsSingle();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Load256(byte* a) => Vector256.ShiftLeft(Avx2.ConvertToVector256Int32((short*)a), 16).AsSingle();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static (Vector128<float> Lower, Vector128<float> Upper) Load128(byte* a)
        {
            var v = Vector128.Load((short*)a);
            return (Vector128.ShiftLeft(Vector128.WidenLower(v), 16).AsSingle(), Vector128.ShiftLeft(Vector128.WidenUpper(v), 16).AsSingle());
        }
    }

    /// <summary>f32 (small codebooks widened once).</summary>
    internal readonly struct Single : ICodebookValues
    {
        public static float Scale
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => 1;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Load512(byte* a, byte* b) => Vector512.Create(Vector256.Load((float*)a), Vector256.Load((float*)b));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Load256(byte* a) => Vector256.Load((float*)a);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static (Vector128<float> Lower, Vector128<float> Upper) Load128(byte* a) => (Vector128.Load((float*)a), Vector128.Load((float*)a + 4));
    }
}
