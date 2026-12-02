using System.Security.Cryptography;
using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary>
/// The managed SHA-256 that Android (linux-bionic) builds use instead of .NET's OpenSSL-backed one (#708) gives the platform's digests,
/// whole and incremental, across block and padding boundaries.
/// </summary>
public sealed class Sha256Tests
{
    [Fact]
    public void ManagedDigestEqualsThePlatformsForEveryLengthAroundTheBlocks()
    {
        var random = new Random(708);
        foreach (int length in Enumerable.Range(0, 200).Concat([255, 256, 1000, 4096, 100_003]))
        {
            var data = new byte[length];
            random.NextBytes(data);
            var managed = new byte[32];
            Sha256.ManagedHash(data, managed);
            Assert.Equal(SHA256.HashData(data), managed);
        }
    }

    [Fact]
    public void KnownAnswers()
    {
        var digest = new byte[32];
        Sha256.ManagedHash(""u8, digest);
        Assert.Equal("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", Convert.ToHexStringLower(digest));
        Sha256.ManagedHash("abc"u8, digest);
        Assert.Equal("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", Convert.ToHexStringLower(digest));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void IncrementalPiecesGiveTheWholeDigestAndResetAfterwards(bool managed)
    {
        var data = new byte[3000];
        new Random(32).NextBytes(data);
        using var hash = Sha256.Create(managed);
        for (int repeat = 0; repeat < 2; repeat++)
        {
            int position = 0;
            foreach (int piece in new[] { 1, 63, 64, 65, 7, 500, 1300 })
            {
                hash.AppendData(data, position, piece);
                position += piece;
            }

            hash.AppendData(data.AsSpan(position));
            Assert.Equal(SHA256.HashData(data), hash.GetHashAndReset());
        }
    }
}
