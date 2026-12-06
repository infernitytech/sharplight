using System.Buffers.Binary;
using System.Globalization;
using System.Text;

namespace Sharplight.Studio.Models;

/// <summary>A float32 matrix in NumPy's <c>.npy</c> format (version 1.0, little-endian, C order), as the Bio page exports per-residue embeddings.</summary>
internal static class NpyMatrix
{
    private static readonly byte[] s_magic = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'];

    /// <summary>Writes a <paramref name="rows"/> × <paramref name="columns"/> matrix.</summary>
    /// <param name="values">The values, row-major.</param>
    /// <param name="rows">Rows.</param>
    /// <param name="columns">Columns.</param>
    public static byte[] Write(ReadOnlySpan<float> values, int rows, int columns)
    {
        if (values.Length != rows * columns)
        {
            throw new ArgumentException($"{values.Length} values are not {rows} × {columns}.", nameof(values));
        }

        string dictionary = string.Create(CultureInfo.InvariantCulture, $"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {columns}), }}");
        // The header (magic, version, length, dictionary, newline) is padded with spaces to a multiple of 64 bytes.
        int unpadded = s_magic.Length + 2 + 2 + dictionary.Length + 1;
        int padding = (64 - (unpadded % 64)) % 64;
        string header = dictionary + new string(' ', padding) + "\n";
        var bytes = new byte[s_magic.Length + 4 + header.Length + (values.Length * 4)];
        s_magic.CopyTo(bytes, 0);
        bytes[6] = 1;
        bytes[7] = 0;
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(8), (ushort)header.Length);
        Encoding.ASCII.GetBytes(header, bytes.AsSpan(10));
        int offset = 10 + header.Length;
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(offset + (i * 4)), values[i]);
        }

        return bytes;
    }

    /// <summary>Reads a matrix written by <see cref="Write"/>.</summary>
    /// <param name="bytes">The file.</param>
    /// <returns>The values (row-major) and the shape.</returns>
    /// <exception cref="InvalidDataException">The file is not a 2-D little-endian float32 <c>.npy</c> matrix.</exception>
    public static (float[] Values, int Rows, int Columns) Read(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < 10 || !bytes[..6].SequenceEqual(s_magic) || bytes[6] != 1)
        {
            throw new InvalidDataException("Not a version 1 .npy file.");
        }

        int length = BinaryPrimitives.ReadUInt16LittleEndian(bytes[8..]);
        string header = Encoding.ASCII.GetString(bytes.Slice(10, length));
        int open = header.IndexOf("'shape': (", StringComparison.Ordinal);
        if (!header.Contains("'<f4'", StringComparison.Ordinal) || header.Contains("'fortran_order': True", StringComparison.Ordinal) || open < 0)
        {
            throw new InvalidDataException("The .npy file is not a C-order float32 matrix.");
        }

        int close = header.IndexOf(')', open);
        var shape = header[(open + 10)..close].Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        if (shape.Length != 2)
        {
            throw new InvalidDataException("The .npy file is not a matrix.");
        }

        int rows = int.Parse(shape[0], CultureInfo.InvariantCulture);
        int columns = int.Parse(shape[1], CultureInfo.InvariantCulture);
        var data = bytes[(10 + length)..];
        if (data.Length != rows * columns * 4)
        {
            throw new InvalidDataException("The .npy file is shorter than its shape.");
        }

        var values = new float[rows * columns];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = BinaryPrimitives.ReadSingleLittleEndian(data[(i * 4)..]);
        }

        return (values, rows, columns);
    }
}
