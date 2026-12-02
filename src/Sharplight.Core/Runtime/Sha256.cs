using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Sharplight.Runtime;

/// <summary>
/// SHA-256 for the engine's content hashes (prefix-cache blocks, compilation cache keys, copy checks). It is
/// <see cref="SHA256"/> / <see cref="IncrementalHash"/> wherever .NET has a crypto library, and a managed implementation in
/// NativeAOT builds for Android (<c>linux-bionic-*</c>, #708): there .NET's crypto loads OpenSSL, which Android does not ship, and
/// the first hash aborts the process ("No usable version of libssl was found") instead of throwing. Use this type, not
/// <see cref="SHA256"/>, in every library a C API or Android host may load.
/// </summary>
internal sealed class Sha256 : IDisposable
{
    /// <summary>Digest length in bytes.</summary>
    public const int HashSizeInBytes = 32;

    private readonly IncrementalHash? _platform;
    private readonly Managed? _managed;

    private Sha256(bool managed)
    {
        if (managed)
        {
            _managed = new Managed();
        }
        else
        {
            _platform = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        }
    }

    /// <summary>
    /// True where the managed implementation runs: the runtime was built for <c>linux-bionic</c> (Android without the .NET for Android
    /// workload), or <c>SHARPLIGHT_MANAGED_SHA256=1</c> asks for it.
    /// </summary>
    public static bool UsesManaged { get; } =
        RuntimeInformation.RuntimeIdentifier.StartsWith("linux-bionic", StringComparison.Ordinal)
        || Environment.GetEnvironmentVariable("SHARPLIGHT_MANAGED_SHA256") == "1";

    /// <summary>An incremental hash (<see cref="AppendData(ReadOnlySpan{byte})"/>, <see cref="GetHashAndReset()"/>).</summary>
    public static Sha256 Create() => new(UsesManaged);

    /// <summary>An incremental hash on the managed implementation or the platform's (tests).</summary>
    internal static Sha256 Create(bool managed) => new(managed);

    /// <summary>The digest of <paramref name="source"/>.</summary>
    public static byte[] HashData(ReadOnlySpan<byte> source)
    {
        var digest = new byte[HashSizeInBytes];
        HashData(source, digest);
        return digest;
    }

    /// <summary>Writes the digest of <paramref name="source"/> to <paramref name="destination"/> (at least 32 bytes); returns 32.</summary>
    public static int HashData(ReadOnlySpan<byte> source, Span<byte> destination)
    {
        if (!UsesManaged)
        {
            return SHA256.HashData(source, destination);
        }

        return ManagedHash(source, destination);
    }

    /// <summary>The digest of the rest of <paramref name="stream"/>.</summary>
    public static async ValueTask<byte[]> HashDataAsync(Stream stream, CancellationToken cancellationToken = default)
    {
        if (!UsesManaged)
        {
            return await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false);
        }

        using var hash = Create();
        var buffer = new byte[1 << 20];
        int read;
        while ((read = await stream.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0)
        {
            hash.AppendData(buffer.AsSpan(0, read));
        }

        return hash.GetHashAndReset();
    }

    /// <summary>The managed implementation alone (tests compare it with <see cref="SHA256"/>).</summary>
    internal static int ManagedHash(ReadOnlySpan<byte> source, Span<byte> destination)
    {
        var managed = new Managed();
        managed.Append(source);
        managed.Finish(destination);
        return HashSizeInBytes;
    }

    public void AppendData(ReadOnlySpan<byte> data)
    {
        if (_platform is not null)
        {
            _platform.AppendData(data);
        }
        else
        {
            _managed!.Append(data);
        }
    }

    public void AppendData(byte[] data, int offset, int count) => AppendData(data.AsSpan(offset, count));

    public byte[] GetHashAndReset()
    {
        var digest = new byte[HashSizeInBytes];
        GetHashAndReset(digest);
        return digest;
    }

    public int GetHashAndReset(Span<byte> destination)
    {
        if (_platform is not null)
        {
            return _platform.GetHashAndReset(destination);
        }

        _managed!.Finish(destination);
        _managed.Reset();
        return HashSizeInBytes;
    }

    public void Dispose() => _platform?.Dispose();

    /// <summary>FIPS 180-4 SHA-256.</summary>
    private sealed class Managed
    {
        private static readonly uint[] s_k =
        [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];

        private readonly uint[] _state = new uint[8];
        private readonly byte[] _block = new byte[64];
        private readonly uint[] _w = new uint[64];
        private int _filled;
        private ulong _length;

        public Managed() => Reset();

        public void Reset()
        {
            _state[0] = 0x6a09e667;
            _state[1] = 0xbb67ae85;
            _state[2] = 0x3c6ef372;
            _state[3] = 0xa54ff53a;
            _state[4] = 0x510e527f;
            _state[5] = 0x9b05688c;
            _state[6] = 0x1f83d9ab;
            _state[7] = 0x5be0cd19;
            _filled = 0;
            _length = 0;
        }

        public void Append(ReadOnlySpan<byte> data)
        {
            _length += (ulong)data.Length;
            if (_filled > 0)
            {
                int take = Math.Min(64 - _filled, data.Length);
                data[..take].CopyTo(_block.AsSpan(_filled));
                _filled += take;
                data = data[take..];
                if (_filled < 64)
                {
                    return;
                }

                Compress(_block);
                _filled = 0;
            }

            while (data.Length >= 64)
            {
                Compress(data[..64]);
                data = data[64..];
            }

            data.CopyTo(_block);
            _filled = data.Length;
        }

        public void Finish(Span<byte> destination)
        {
            ulong bits = _length * 8;
            _block[_filled++] = 0x80;
            if (_filled > 56)
            {
                _block.AsSpan(_filled).Clear();
                Compress(_block);
                _filled = 0;
            }

            _block.AsSpan(_filled, 56 - _filled).Clear();
            BinaryPrimitives.WriteUInt64BigEndian(_block.AsSpan(56), bits);
            Compress(_block);
            for (int i = 0; i < 8; i++)
            {
                BinaryPrimitives.WriteUInt32BigEndian(destination[(i * 4)..], _state[i]);
            }
        }

        private void Compress(ReadOnlySpan<byte> block)
        {
            var w = _w;
            for (int i = 0; i < 16; i++)
            {
                w[i] = BinaryPrimitives.ReadUInt32BigEndian(block[(i * 4)..]);
            }

            for (int i = 16; i < 64; i++)
            {
                uint s0 = BitOperations.RotateRight(w[i - 15], 7) ^ BitOperations.RotateRight(w[i - 15], 18) ^ (w[i - 15] >> 3);
                uint s1 = BitOperations.RotateRight(w[i - 2], 17) ^ BitOperations.RotateRight(w[i - 2], 19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16] + s0 + w[i - 7] + s1;
            }

            uint a = _state[0], b = _state[1], c = _state[2], d = _state[3], e = _state[4], f = _state[5], g = _state[6], h = _state[7];
            for (int i = 0; i < 64; i++)
            {
                uint t1 = h + (BitOperations.RotateRight(e, 6) ^ BitOperations.RotateRight(e, 11) ^ BitOperations.RotateRight(e, 25))
                    + ((e & f) ^ (~e & g)) + s_k[i] + w[i];
                uint t2 = (BitOperations.RotateRight(a, 2) ^ BitOperations.RotateRight(a, 13) ^ BitOperations.RotateRight(a, 22))
                    + ((a & b) ^ (a & c) ^ (b & c));
                h = g;
                g = f;
                f = e;
                e = d + t1;
                d = c;
                c = b;
                b = a;
                a = t1 + t2;
            }

            _state[0] += a;
            _state[1] += b;
            _state[2] += c;
            _state[3] += d;
            _state[4] += e;
            _state[5] += f;
            _state[6] += g;
            _state[7] += h;
        }
    }
}
