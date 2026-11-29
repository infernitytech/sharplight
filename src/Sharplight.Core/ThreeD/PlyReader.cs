using System.Buffers.Binary;
using System.Globalization;
using System.Text;

namespace Sharplight.ThreeD;

/// <summary>The PLY reader behind <see cref="MeshFiles.ReadPly(Stream)"/>: ASCII and binary little-endian, vertices (position, normal, colour) and faces.</summary>
internal sealed class PlyReader
{
    private readonly Stream _stream;
    private readonly List<Element> _elements = [];
    private bool _binary;

    public PlyReader(Stream stream)
    {
        _stream = stream;
    }

    public Mesh3D Read()
    {
        ReadHeader();
        float[] positions = [];
        float[]? normals = null;
        byte[]? colors = null;
        var indices = new List<int>();
        var text = _binary ? null : new AsciiTokens(_stream);
        foreach (var element in _elements)
        {
            bool vertex = element.Name == "vertex";
            bool face = element.Name == "face";
            int x = element.IndexOf("x");
            int y = element.IndexOf("y");
            int z = element.IndexOf("z");
            int nx = element.IndexOf("nx");
            int ny = element.IndexOf("ny");
            int nz = element.IndexOf("nz");
            int r = element.IndexOf("red");
            int g = element.IndexOf("green");
            int b = element.IndexOf("blue");
            int list = element.Properties.FindIndex(property => property.ListCount is not null);
            if (vertex)
            {
                if (x < 0 || y < 0 || z < 0)
                {
                    throw new InvalidDataException("The PLY vertex element has no x, y, z.");
                }

                positions = new float[checked(element.Count * 3)];
                normals = nx >= 0 && ny >= 0 && nz >= 0 ? new float[positions.Length] : null;
                colors = r >= 0 && g >= 0 && b >= 0 ? new byte[positions.Length] : null;
            }

            var values = new double[element.Properties.Count];
            var corners = new List<int>();
            for (int i = 0; i < element.Count; i++)
            {
                corners.Clear();
                for (int p = 0; p < element.Properties.Count; p++)
                {
                    var property = element.Properties[p];
                    if (property.ListCount is { } countType)
                    {
                        int count = checked((int)ReadValue(countType, text));
                        for (int c = 0; c < count; c++)
                        {
                            corners.Add(checked((int)ReadValue(property.Type, text)));
                        }
                    }
                    else
                    {
                        values[p] = ReadValue(property.Type, text);
                    }
                }

                if (vertex)
                {
                    positions[3 * i] = (float)values[x];
                    positions[(3 * i) + 1] = (float)values[y];
                    positions[(3 * i) + 2] = (float)values[z];
                    if (normals is not null)
                    {
                        normals[3 * i] = (float)values[nx];
                        normals[(3 * i) + 1] = (float)values[ny];
                        normals[(3 * i) + 2] = (float)values[nz];
                    }

                    if (colors is not null)
                    {
                        colors[3 * i] = Channel(values[r], element.Properties[r].Type);
                        colors[(3 * i) + 1] = Channel(values[g], element.Properties[g].Type);
                        colors[(3 * i) + 2] = Channel(values[b], element.Properties[b].Type);
                    }
                }
                else if (face && list >= 0)
                {
                    for (int c = 2; c < corners.Count; c++)
                    {
                        indices.Add(corners[0]);
                        indices.Add(corners[c - 1]);
                        indices.Add(corners[c]);
                    }
                }
            }
        }

        try
        {
            return new Mesh3D(positions, indices.ToArray(), colors, normals);
        }
        catch (ArgumentException error)
        {
            throw new InvalidDataException($"The PLY file is inconsistent: {error.Message}", error);
        }
    }

    private static byte Channel(double value, string type)
        => type is "float" or "float32" or "double" or "float64" ? (byte)Math.Clamp(Math.Round(value * 255), 0, 255) : (byte)Math.Clamp(value, 0, 255);

    private void ReadHeader()
    {
        if (ReadLine() != "ply")
        {
            throw new InvalidDataException("Not a PLY file.");
        }

        while (true)
        {
            string line = ReadLine() ?? throw new InvalidDataException("The PLY header has no end_header.");
            string[] parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length == 0 || parts[0] is "comment" or "obj_info")
            {
                continue;
            }

            switch (parts[0])
            {
                case "format":
                    _binary = parts.Length > 1 && parts[1] switch
                    {
                        "ascii" => false,
                        "binary_little_endian" => true,
                        _ => throw new InvalidDataException($"PLY format {parts[1]} is not supported (ASCII and binary little-endian are)."),
                    };
                    break;
                case "element" when parts.Length == 3:
                    _elements.Add(new Element(parts[1], int.Parse(parts[2], CultureInfo.InvariantCulture)));
                    break;
                case "property" when _elements.Count > 0 && parts.Length == 3:
                    _elements[^1].Properties.Add(new Property(parts[2], parts[1], null));
                    break;
                case "property" when _elements.Count > 0 && parts.Length == 5 && parts[1] == "list":
                    _elements[^1].Properties.Add(new Property(parts[4], parts[3], parts[2]));
                    break;
                case "end_header":
                    return;
                default:
                    throw new InvalidDataException($"Unexpected PLY header line: {line}");
            }
        }
    }

    private string? ReadLine()
    {
        var bytes = new List<byte>();
        while (true)
        {
            int next = _stream.ReadByte();
            if (next < 0)
            {
                return bytes.Count == 0 ? null : Encoding.ASCII.GetString([.. bytes]);
            }

            if (next == '\n')
            {
                return Encoding.ASCII.GetString([.. bytes]).TrimEnd('\r');
            }

            bytes.Add((byte)next);
        }
    }

    private double ReadValue(string type, AsciiTokens? text)
    {
        if (text is not null)
        {
            return double.Parse(text.Next(), NumberStyles.Float, CultureInfo.InvariantCulture);
        }

        Span<byte> buffer = stackalloc byte[8];
        int size = type switch
        {
            "char" or "int8" or "uchar" or "uint8" => 1,
            "short" or "int16" or "ushort" or "uint16" => 2,
            "int" or "int32" or "uint" or "uint32" or "float" or "float32" => 4,
            "double" or "float64" => 8,
            _ => throw new InvalidDataException($"Unknown PLY property type {type}."),
        };
        _stream.ReadExactly(buffer[..size]);
        return type switch
        {
            "char" or "int8" => (sbyte)buffer[0],
            "uchar" or "uint8" => buffer[0],
            "short" or "int16" => BinaryPrimitives.ReadInt16LittleEndian(buffer),
            "ushort" or "uint16" => BinaryPrimitives.ReadUInt16LittleEndian(buffer),
            "int" or "int32" => BinaryPrimitives.ReadInt32LittleEndian(buffer),
            "uint" or "uint32" => BinaryPrimitives.ReadUInt32LittleEndian(buffer),
            "float" or "float32" => BinaryPrimitives.ReadSingleLittleEndian(buffer),
            _ => BinaryPrimitives.ReadDoubleLittleEndian(buffer),
        };
    }

    private sealed record Property(string Name, string Type, string? ListCount);

    private sealed record Element(string Name, int Count)
    {
        public List<Property> Properties { get; } = [];

        public int IndexOf(string name) => Properties.FindIndex(property => property.Name == name && property.ListCount is null);
    }

    private sealed class AsciiTokens(Stream stream)
    {
        private readonly StreamReader _reader = new(stream, Encoding.ASCII, detectEncodingFromByteOrderMarks: false, leaveOpen: true);
        private string[] _tokens = [];
        private int _next;

        public string Next()
        {
            while (_next >= _tokens.Length)
            {
                string line = _reader.ReadLine() ?? throw new InvalidDataException("The PLY file ends early.");
                _tokens = line.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
                _next = 0;
            }

            return _tokens[_next++];
        }
    }
}
