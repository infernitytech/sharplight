using System.Runtime.InteropServices;

namespace Sharplight.Shaders;

/// <summary>
/// SPIR-V rewrite for Vulkan devices without <c>shaderFloat16</c> (#746): Slang compiles <c>f16tof32</c> / <c>f32tof16</c> through the
/// 16-bit float type (<c>OpBitcast</c> of the 16-bit integer to <c>half</c>, then <c>OpFConvert</c>; or the reverse), and any
/// <c>OpTypeFloat 16</c> makes it declare the <c>Float16</c> capability, which such a device refuses. When every 16-bit float value of
/// a module is only such a conversion, the pairs become GLSL.std.450 <c>UnpackHalf2x16</c> / <c>PackHalf2x16</c> on 32-bit integers,
/// and the <c>half</c> type and the capability go. <c>UnpackHalf2x16</c> is exact; <c>PackHalf2x16</c> leaves the rounding to the driver
/// (RADV truncates: <c>v_cvt_pkrtz_f16_f32</c>, #980), so the value is first rounded to f16 precision, ties to even, by its bits
/// (<see cref="RoundToHalf"/>), and the pack only ever sees values it represents exactly: the result is <c>OpFConvert</c>'s. A module with any other use of a
/// 16-bit float (f16 arithmetic, loads, vectors) is returned unchanged: the lowering only emits those where the device has
/// <c>DeviceFeatures.Float16</c>.
/// </summary>
internal static class SpirvHalfConversions
{
    private const uint MagicNumber = 0x07230203;
    private const int HeaderWords = 5;
    private const int BoundWord = 3;
    private const uint CapabilityFloat16 = 9;
    private const uint GlslUnpackHalf2x16 = 62;
    private const uint GlslPackHalf2x16 = 58;
    private const uint GlslRoundEven = 2;
    private const uint GlslFAbs = 4;

    private const ushort OpName = 5;
    private const ushort OpMemberName = 6;
    private const ushort OpLine = 8;
    private const ushort OpExtension = 10;
    private const ushort OpExtInstImport = 11;
    private const ushort OpExtInst = 12;
    private const ushort OpCapability = 17;
    private const ushort OpNop = 0;
    private const ushort OpUndef = 1;
    private const ushort OpTypeVoid = 19;
    private const ushort OpTypeInt = 21;
    private const ushort OpTypeFloat = 22;
    private const ushort OpTypeVector = 23;
    private const ushort OpTypeMatrix = 24;
    private const ushort OpTypeImage = 25;
    private const ushort OpTypeArray = 28;
    private const ushort OpTypeRuntimeArray = 29;
    private const ushort OpTypeStruct = 30;
    private const ushort OpTypePointer = 32;
    private const ushort OpTypeFunction = 33;
    private const ushort OpTypeForwardPointer = 39;
    private const ushort OpConstant = 43;
    private const ushort OpConstantComposite = 44;
    private const ushort OpConstantNull = 46;
    private const ushort OpSpecConstant = 50;
    private const ushort OpSpecConstantComposite = 51;
    private const ushort OpSpecConstantOp = 52;
    private const ushort OpFunctionEnd = 56;
    private const ushort OpVariable = 59;
    private const ushort OpLoad = 61;
    private const ushort OpStore = 62;
    private const ushort OpCopyMemory = 63;
    private const ushort OpCopyMemorySized = 64;
    private const ushort OpDecorate = 71;
    private const ushort OpGroupMemberDecorate = 75;
    private const ushort OpVectorShuffle = 79;
    private const ushort OpCompositeInsert = 82;
    private const ushort OpAtomicStore = 228;
    private const ushort OpControlBarrier = 224;
    private const ushort OpMemoryBarrier = 225;
    private const ushort OpLoopMerge = 246;
    private const ushort OpSelectionMerge = 247;
    private const ushort OpLabel = 248;
    private const ushort OpBranch = 249;
    private const ushort OpBranchConditional = 250;
    private const ushort OpSwitch = 251;
    private const ushort OpKill = 252;
    private const ushort OpReturn = 253;
    private const ushort OpReturnValue = 254;
    private const ushort OpUnreachable = 255;
    private const ushort OpDecorateId = 332;
    private const ushort OpTypeCooperativeMatrixKHR = 4456;
    private const ushort OpCooperativeMatrixStoreKHR = 4458;
    private const ushort OpDecorateString = 5632;
    private const ushort OpMemberDecorateString = 5633;
    private const ushort OpTypeCooperativeMatrixNV = 5358;
    private const ushort OpCooperativeMatrixStoreNV = 5360;
    private const ushort OpFunction = 54;
    private const ushort OpCompositeConstruct = 80;
    private const ushort OpCompositeExtract = 81;
    private const ushort OpFConvert = 115;
    private const ushort OpUConvert = 113;
    private const ushort OpSConvert = 114;
    private const ushort OpBitcast = 124;
    private const ushort OpTypeBool = 20;
    private const ushort OpIAdd = 128;
    private const ushort OpFMul = 133;
    private const ushort OpSelect = 169;
    private const ushort OpFOrdLessThan = 184;
    private const ushort OpFOrdGreaterThanEqual = 190;
    private const ushort OpShiftRightLogical = 194;
    private const ushort OpBitwiseAnd = 199;
    private const ushort OpNoLine = 317;

    /// <summary>
    /// Returns <paramref name="code"/> without 16-bit float types when its only uses are the conversions above, else
    /// <paramref name="code"/> itself.
    /// </summary>
    public static byte[] Rewrite(byte[] code)
    {
        if (code.Length < HeaderWords * 4 || code.Length % 4 != 0)
        {
            return code;
        }

        var words = MemoryMarshal.Cast<byte, uint>(code.AsSpan()).ToArray();
        if (words[0] != MagicNumber)
        {
            return code;
        }

        var rewritten = RewriteWords(words);
        return rewritten is null ? code : MemoryMarshal.AsBytes(rewritten.AsSpan()).ToArray();
    }

    /// <summary>True when <paramref name="code"/> declares the <c>Float16</c> capability (tests, diagnostics).</summary>
    public static bool DeclaresFloat16(ReadOnlySpan<byte> code)
    {
        var words = MemoryMarshal.Cast<byte, uint>(code[..(code.Length & ~3)]);
        for (int at = HeaderWords; at < words.Length;)
        {
            int count = (int)(words[at] >> 16);
            if (count == 0)
            {
                break;
            }

            if ((ushort)words[at] == OpCapability && count == 2 && words[at + 1] == CapabilityFloat16)
            {
                return true;
            }

            at += count;
        }

        return false;
    }

    private static uint Word(ushort op, int count) => ((uint)count << 16) | op;

    private static uint[]? RewriteWords(uint[] words)
    {
        var instructions = new List<int>();
        for (int at = HeaderWords; at < words.Length;)
        {
            int count = (int)(words[at] >> 16);
            if (count == 0 || at + count > words.Length)
            {
                return null;
            }

            instructions.Add(at);
            at += count;
        }

        // Types: the scalar half, 16-bit integers, 32-bit float / uint / float2, the GLSL.std.450 import.
        uint half = 0, f32 = 0, u32 = 0, float2 = 0, glsl = 0, boolType = 0;
        bool f64 = false;
        var ints16 = new Dictionary<uint, bool>();
        foreach (int at in instructions)
        {
            ushort op = (ushort)words[at];
            switch (op)
            {
                case OpTypeFloat when words[at + 2] == 16:
                    if (half != 0 || (words[at] >> 16) != 3)
                    {
                        return null;
                    }

                    half = words[at + 1];
                    break;
                case OpTypeFloat when words[at + 2] == 32 && (words[at] >> 16) == 3:
                    f32 = words[at + 1];
                    break;
                case OpTypeFloat:
                    f64 = true;
                    break;
                case OpTypeInt when words[at + 2] == 16:
                    ints16[words[at + 1]] = words[at + 3] != 0;
                    break;
                case OpTypeInt when words[at + 2] == 32 && words[at + 3] == 0:
                    u32 = words[at + 1];
                    break;
                case OpTypeBool:
                    boolType = words[at + 1];
                    break;
                case OpExtInstImport when DecodeString(words, at + 2, at + (int)(words[at] >> 16)) == "GLSL.std.450":
                    glsl = words[at + 1];
                    break;
            }
        }

        // Without other float widths, the operand of a conversion to half is an f32 scalar.
        if (half == 0 || f32 == 0 || f64)
        {
            return null;
        }

        foreach (int at in instructions)
        {
            if ((ushort)words[at] == OpTypeVector && words[at + 1] is var id && words[at + 2] == f32 && words[at + 3] == 2)
            {
                float2 = id;
            }
        }

        // Every value of type half: an unpack (bitcast of a 16-bit integer, read by one conversion to f32) or a pack (conversion of an
        // f32, read by one bitcast to a 16-bit integer).
        var producers = new Dictionary<uint, int>();
        var producerAt = new HashSet<int>();
        foreach (int at in instructions)
        {
            ushort op = (ushort)words[at];
            int count = (int)(words[at] >> 16);
            if (op is OpBitcast or OpFConvert && count == 4 && words[at + 1] == half)
            {
                producers[words[at + 2]] = at;
                producerAt.Add(at);
            }
        }

        var consumers = new Dictionary<uint, int>();
        bool inFunctions = false;
        foreach (int at in instructions)
        {
            ushort op = (ushort)words[at];
            int count = (int)(words[at] >> 16);
            inFunctions |= op == OpFunction;
            if (op is OpName or OpMemberName || producerAt.Contains(at) || op == OpTypeFloat && words[at + 1] == half)
            {
                continue;
            }

            if (op is >= OpDecorate and <= OpGroupMemberDecorate or OpDecorateId or OpDecorateString or OpMemberDecorateString)
            {
                // A decoration of the type or of a converted value (precision, rounding mode) is not one this rewrite keeps.
                if (words[at + 1] == half || producers.ContainsKey(words[at + 1]))
                {
                    return null;
                }

                continue;
            }

            if (IsTypeDeclaration(op))
            {
                // A composite, pointer or function type of half: loads, stores, vectors, parameters.
                for (int i = at + 2; i < at + count; i++)
                {
                    if (words[i] == half && TypeOperandIsId(op, i - at))
                    {
                        return null;
                    }
                }

                continue;
            }

            if (!inFunctions && op is not (OpConstant or OpConstantComposite or OpConstantNull or OpSpecConstant or OpSpecConstantComposite or OpSpecConstantOp
                    or OpUndef or OpVariable))
            {
                continue;
            }

            // A value of type half other than the conversions: f16 arithmetic, constants, loads, selects, phis.
            if (count >= 3 && words[at + 1] == half && HasResultType(op))
            {
                return null;
            }

            if (!inFunctions)
            {
                continue;
            }

            int end = at + IdOperandsEnd(op, count);
            for (int i = at + 1; i < end; i++)
            {
                if (!producers.ContainsKey(words[i]))
                {
                    continue;
                }

                if (consumers.ContainsKey(words[i]) || i != at + 3 || count != 4 || op is not (OpBitcast or OpFConvert))
                {
                    return null;
                }

                consumers[words[i]] = at;
            }
        }

        var rewrites = new Dictionary<int, uint[]>();
        var dropped = new HashSet<int>();
        uint bound = words[BoundWord];
        var newGlobals = new List<uint>();
        if (u32 == 0)
        {
            u32 = bound++;
            newGlobals.AddRange([Word(OpTypeInt, 4), u32, 32, 0]);
        }

        if (float2 == 0)
        {
            float2 = bound++;
            newGlobals.AddRange([Word(OpTypeVector, 4), float2, f32, 2]);
        }

        RoundingIds? rounding = null;
        uint[]? import = null;
        if (glsl == 0)
        {
            glsl = bound++;
            import = [Word(OpExtInstImport, 6), glsl, .. EncodeString("GLSL.std.450")];
        }

        foreach (var (value, producer) in producers)
        {
            if (!consumers.TryGetValue(value, out int consumer))
            {
                return null;
            }

            ushort producerOp = (ushort)words[producer];
            ushort consumerOp = (ushort)words[consumer];
            // A bitcast to half reads a 16-bit scalar: an integer unless it is itself a half value.
            if (producerOp == OpBitcast && consumerOp == OpFConvert && !producers.ContainsKey(words[producer + 3]) && words[consumer + 1] == f32)
            {
                // half h = bitcast(u16 x); float f = fconvert(h)  ->  uint w = uconvert(x); float2 h = UnpackHalf2x16(w); f = h.x
                uint wide = bound++;
                rewrites[producer] =
                [
                    Word(OpUConvert, 4), u32, wide, words[producer + 3],
                    Word(OpExtInst, 6), float2, value, glsl, GlslUnpackHalf2x16, wide,
                ];
                rewrites[consumer] = [Word(OpCompositeExtract, 5), f32, words[consumer + 2], value, 0];
            }
            else if (producerOp == OpFConvert && consumerOp == OpBitcast && ints16.TryGetValue(words[consumer + 1], out bool signed))
            {
                // half h = fconvert(float f); u16 x = bitcast(h)  ->  float r = RoundToHalf(f); uint h = PackHalf2x16(float2(r, r));
                // x = uconvert(h)
                if (rounding is null)
                {
                    if (boolType == 0)
                    {
                        boolType = bound++;
                        newGlobals.AddRange([Word(OpTypeBool, 2), boolType]);
                    }

                    rounding = RoundingIds.Declare(newGlobals, ref bound, u32, f32, boolType);
                }

                var code = new List<uint>();
                uint rounded = RoundToHalf(code, ref bound, rounding, glsl, words[producer + 3]);
                uint pair = bound++;
                code.AddRange(
                [
                    Word(OpCompositeConstruct, 5), float2, pair, rounded, rounded,
                    Word(OpExtInst, 6), u32, value, glsl, GlslPackHalf2x16, pair,
                ]);
                rewrites[producer] = [.. code];
                rewrites[consumer] = [Word(signed ? OpSConvert : OpUConvert, 4), words[consumer + 1], words[consumer + 2], value];
            }
            else
            {
                return null;
            }
        }

        var removedIds = new HashSet<uint> { half };
        var body = new List<uint>(words.Length + 16 * producers.Count + 16);
        body.AddRange(words.AsSpan(0, HeaderWords));
        bool importWritten = import is null;
        bool globalsWritten = false;
        foreach (int at in instructions)
        {
            ushort op = (ushort)words[at];
            int count = (int)(words[at] >> 16);
            if (!importWritten && op is not (OpCapability or OpExtension or OpExtInstImport))
            {
                body.AddRange(import!);
                importWritten = true;
            }

            if (!globalsWritten && op == OpFunction)
            {
                body.AddRange(newGlobals);
                globalsWritten = true;
            }

            if (op == OpCapability && words[at + 1] == CapabilityFloat16
                || op == OpTypeFloat && words[at + 1] == half
                || op is OpName or OpMemberName && removedIds.Contains(words[at + 1]))
            {
                continue;
            }

            if (rewrites.TryGetValue(at, out var replacement))
            {
                body.AddRange(replacement);
                continue;
            }

            body.AddRange(words.AsSpan(at, count));
        }

        if (!globalsWritten)
        {
            return null;
        }

        body[BoundWord] = bound;
        return [.. body];
    }

    /// <summary>The types and constants <see cref="RoundToHalf"/> uses, declared once per module.</summary>
    private sealed record RoundingIds(uint U32, uint F32, uint Bool, uint Thirteen, uint One, uint Bias, uint Mask, uint MinNormal, uint Scale,
        uint InverseScale, uint Overflow, uint Infinity)
    {
        public static RoundingIds Declare(List<uint> globals, ref uint bound, uint u32, uint f32, uint boolType)
        {
            uint Constant(List<uint> g, ref uint b, uint type, uint bits)
            {
                uint id = b++;
                g.AddRange([Word(OpConstant, 4), type, id, bits]);
                return id;
            }

            return new RoundingIds(u32, f32, boolType,
                Constant(globals, ref bound, u32, 13),
                Constant(globals, ref bound, u32, 1),
                Constant(globals, ref bound, u32, 0x0FFF),
                Constant(globals, ref bound, u32, 0xFFFFE000),
                Constant(globals, ref bound, f32, BitConverter.SingleToUInt32Bits(6.103515625e-5f)),
                Constant(globals, ref bound, f32, BitConverter.SingleToUInt32Bits(16777216f)),
                Constant(globals, ref bound, f32, BitConverter.SingleToUInt32Bits(1f / 16777216f)),
                Constant(globals, ref bound, f32, BitConverter.SingleToUInt32Bits(65536f)),
                Constant(globals, ref bound, f32, BitConverter.SingleToUInt32Bits(float.PositiveInfinity)));
        }
    }

    /// <summary>
    /// Appends the instructions rounding the f32 <paramref name="value"/> to f16 precision, ties to even, and returns the result's id:
    /// <c>|f| &lt; 2^-14 ? RoundEven(f * 2^24) * 2^-24 : (|n| &gt;= 65536 ? f * inf : n)</c> with
    /// <c>n = asfloat((bits + 0xFFF + ((bits &gt;&gt; 13) &amp; 1)) &amp; 0xFFFFE000)</c>. Finite results are f16 values (subnormals included),
    /// overflow gives the signed infinity, NaN stays NaN (also one whose payload sits in the low 13 bits: n is then inf, f * inf NaN).
    /// </summary>
    private static uint RoundToHalf(List<uint> code, ref uint bound, RoundingIds c, uint glsl, uint value)
    {
        uint bits = bound++, shifted = bound++, odd = bound++, biased = bound++, sum = bound++, masked = bound++, normal = bound++;
        uint magnitude = bound++, small = bound++, scaled = bound++, even = bound++, subnormal = bound++;
        uint normalMagnitude = bound++, overflows = bound++, infinite = bound++, large = bound++, result = bound++;
        code.AddRange(
        [
            Word(OpBitcast, 4), c.U32, bits, value,
            Word(OpShiftRightLogical, 5), c.U32, shifted, bits, c.Thirteen,
            Word(OpBitwiseAnd, 5), c.U32, odd, shifted, c.One,
            Word(OpIAdd, 5), c.U32, biased, bits, c.Bias,
            Word(OpIAdd, 5), c.U32, sum, biased, odd,
            Word(OpBitwiseAnd, 5), c.U32, masked, sum, c.Mask,
            Word(OpBitcast, 4), c.F32, normal, masked,
            Word(OpExtInst, 6), c.F32, magnitude, glsl, GlslFAbs, value,
            Word(OpFOrdLessThan, 5), c.Bool, small, magnitude, c.MinNormal,
            Word(OpFMul, 5), c.F32, scaled, value, c.Scale,
            Word(OpExtInst, 6), c.F32, even, glsl, GlslRoundEven, scaled,
            Word(OpFMul, 5), c.F32, subnormal, even, c.InverseScale,
            Word(OpExtInst, 6), c.F32, normalMagnitude, glsl, GlslFAbs, normal,
            Word(OpFOrdGreaterThanEqual, 5), c.Bool, overflows, normalMagnitude, c.Overflow,
            Word(OpFMul, 5), c.F32, infinite, value, c.Infinity,
            Word(OpSelect, 6), c.F32, large, overflows, infinite, normal,
            Word(OpSelect, 6), c.F32, result, small, subnormal, large,
        ]);
        return result;
    }

    private static bool IsTypeDeclaration(ushort op) => op is >= OpTypeVoid and <= OpTypeForwardPointer or OpTypeCooperativeMatrixKHR or OpTypeCooperativeMatrixNV;

    /// <summary>Whether operand <paramref name="word"/> of a type declaration is an id (the others are literals: widths, counts, storage classes).</summary>
    private static bool TypeOperandIsId(ushort op, int word) => op switch
    {
        OpTypeVector or OpTypeMatrix or OpTypeImage or OpTypeRuntimeArray or OpTypeArray => word == 2 || op == OpTypeArray && word == 3,
        OpTypePointer => word == 3,
        OpTypeStruct or OpTypeFunction or OpTypeCooperativeMatrixKHR or OpTypeCooperativeMatrixNV => true,
        _ => false,
    };

    /// <summary>
    /// Whether word 1 of an instruction in a function body or a constant is its result type (not a branch target, pointer or scope).
    /// </summary>
    private static bool HasResultType(ushort op) => op is not (OpStore or OpCopyMemory or OpCopyMemorySized or OpBranch or OpBranchConditional or OpSwitch
        or OpReturnValue or OpSelectionMerge or OpLoopMerge or OpLabel or OpControlBarrier or OpMemoryBarrier or OpLine or OpNoLine or OpFunctionEnd
        or OpReturn or OpKill or OpUnreachable or OpAtomicStore or OpCooperativeMatrixStoreKHR or OpCooperativeMatrixStoreNV or OpNop);

    /// <summary>
    /// End (in words from the instruction start) of the operands that may be ids: trailing literals (indices, memory operands, merge
    /// masks, the extended instruction number) are cut off, so a literal equal to a converted value's id does not count as a use.
    /// </summary>
    private static int IdOperandsEnd(ushort op, int count) => op switch
    {
        OpCompositeExtract => Math.Min(count, 4),
        OpCompositeInsert or OpVectorShuffle => Math.Min(count, 5),
        OpLoad => Math.Min(count, 4),
        OpStore => Math.Min(count, 3),
        OpSelectionMerge => Math.Min(count, 2),
        OpLoopMerge => Math.Min(count, 3),
        OpBranchConditional => Math.Min(count, 4),
        OpSwitch => Math.Min(count, 3),
        _ => count,
    };

    private static string DecodeString(uint[] words, int from, int end)
    {
        var bytes = MemoryMarshal.AsBytes(words.AsSpan(from, end - from));
        int length = bytes.IndexOf((byte)0);
        return System.Text.Encoding.UTF8.GetString(length < 0 ? bytes : bytes[..length]);
    }

    private static uint[] EncodeString(string s)
    {
        var bytes = System.Text.Encoding.UTF8.GetBytes(s);
        var result = new uint[bytes.Length / 4 + 1];
        bytes.CopyTo(MemoryMarshal.AsBytes(result.AsSpan()));
        return result;
    }
}
