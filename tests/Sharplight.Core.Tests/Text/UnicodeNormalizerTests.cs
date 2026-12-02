using System.Globalization;
using System.IO.Compression;
using System.Text;
using Xunit;

namespace Sharplight.Text.Tests;

/// <summary>
/// The managed normalizer (#646) against the Unicode conformance file (NormalizationTest.txt of the tables' version) and, where
/// .NET normalizes through ICU, against <see cref="string.Normalize(NormalizationForm)"/>. Also runs in CI with
/// <c>DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1</c>, where <c>string.Normalize</c> returns its input unchanged.
/// </summary>
public class UnicodeNormalizerTests
{
    private static readonly NormalizationForm[] s_forms =
        [NormalizationForm.FormC, NormalizationForm.FormD, NormalizationForm.FormKC, NormalizationForm.FormKD];

    // Multilingual text with precomposed and decomposed letters, compatibility forms, Hangul, supplementary characters and
    // out-of-order combining marks.
    private static readonly string[] s_samples =
    [
        "Café crème brûlée, naïve coöperation",
        "Café crème",
        "Ελληνικά: ἄνθρωπος, Ἀθῆναι",
        "Русский: йод, Ёлка",
        "Tiếng Việt: Người, chữ Quốc ngữ",
        "한국어 텍스트: 한글 ᄒᆞᆫ",
        "日本語：ｶﾀｶﾅ　ﾊﾟﾋﾟﾌﾟ　が　ガ　㍻",
        "ﬁﬂ ① ½ ㎏ ℡ Å Ω ™ ẛ̣",
        "ậ ậ q̣̇ 각",
        "हिन्दी: क़ ड़ ज़",
        "বাংলা: য় ড়",
        "עברית: שׁ בּ",
        "𝐀𝐁𝐂 𝔘𝔫𝔦𝔠𝔬𝔡𝔢 😀👍🏽",
        "\U0001D15E\U0001D165 \U00011099\U000110BA",
        "plain ASCII stays as it is",
    ];

    public static TheoryData<NormalizationForm> Forms() => [.. s_forms];

    [Theory]
    [MemberData(nameof(Forms))]
    public void ConformanceFile(NormalizationForm form)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", $"NormalizationTest-{UnicodeNormalizer.UnicodeVersion}.txt.gz");
        using var reader = new StreamReader(new GZipStream(File.OpenRead(path), CompressionMode.Decompress));
        int checkedLines = 0;
        var failures = new List<string>();
        while (reader.ReadLine() is { } line)
        {
            int hash = line.IndexOf('#', StringComparison.Ordinal);
            string data = (hash >= 0 ? line[..hash] : line).Trim();
            if (data.Length == 0 || data[0] == '@')
            {
                continue;
            }

            // c1;c2;c3;c4;c5: NFC = c2, NFD = c3, NFKC = c4, NFKD = c5 of each source column.
            string[] c = data.Split(';').Take(5).Select(Parse).ToArray();
            var (sources, expected) = form switch
            {
                NormalizationForm.FormC => (new[] { c[0], c[1], c[2] }, c[1]),
                NormalizationForm.FormD => (new[] { c[0], c[1], c[2] }, c[2]),
                NormalizationForm.FormKC => (c, c[3]),
                _ => (c, c[4]),
            };
            if (form is NormalizationForm.FormC or NormalizationForm.FormD)
            {
                Check(new[] { c[3], c[4] }, form is NormalizationForm.FormC ? c[3] : c[4]);
            }

            Check(sources, expected);
            checkedLines++;
        }

        Assert.True(checkedLines > 19000, $"only {checkedLines} lines");
        Assert.True(failures.Count == 0, string.Join('\n', failures.Take(20)));

        void Check(string[] inputs, string expected)
        {
            foreach (string s in inputs)
            {
                string actual = UnicodeNormalizer.Normalize(s, form);
                if (actual != expected)
                {
                    failures.Add($"{form} {Hex(s)}: {Hex(actual)}, expected {Hex(expected)}");
                }

                if (UnicodeNormalizer.IsNormalized(s, form) != (s == expected))
                {
                    failures.Add($"{form} IsNormalized {Hex(s)}");
                }
            }
        }
    }

    // Part 1 of the conformance file lists every character with a decomposition; all others must be unchanged by every form.
    [Fact]
    public void CharactersOutsideTheFileAreUnchanged()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", $"NormalizationTest-{UnicodeNormalizer.UnicodeVersion}.txt.gz");
        using var reader = new StreamReader(new GZipStream(File.OpenRead(path), CompressionMode.Decompress));
        var listed = new HashSet<int>();
        bool part1 = false;
        while (reader.ReadLine() is { } line)
        {
            if (line.StartsWith('@'))
            {
                part1 = line.StartsWith("@Part1", StringComparison.Ordinal);
                continue;
            }

            if (part1 && line.Length > 0 && line[0] != '#')
            {
                listed.Add(int.Parse(line[..line.IndexOf(';', StringComparison.Ordinal)], NumberStyles.HexNumber, CultureInfo.InvariantCulture));
            }
        }

        Assert.True(listed.Count > 5000);
        for (int cp = 0; cp <= 0x10FFFF; cp++)
        {
            if (listed.Contains(cp) || (cp >= 0xD800 && cp <= 0xDFFF))
            {
                continue;
            }

            string s = char.ConvertFromUtf32(cp);
            foreach (var form in s_forms)
            {
                Assert.True(ReferenceEquals(s, UnicodeNormalizer.Normalize(s, form)), $"{form} changes U+{cp:X4}");
            }
        }
    }

    [Fact]
    public void UnpairedSurrogatesPassThrough()
    {
        string s = "a\uD800é\uDC00z";
        Assert.Equal("a\uD800é\uDC00z", UnicodeNormalizer.Normalize(s, NormalizationForm.FormC));
        Assert.Equal(s, UnicodeNormalizer.Normalize(s, NormalizationForm.FormD));
    }

    [Fact]
    public void NormalizedInputComesBackAsTheSameInstance()
    {
        string s = "Café 한국어 plain";
        Assert.Same(s, UnicodeNormalizer.Normalize(s, NormalizationForm.FormC));
        Assert.True(UnicodeNormalizer.IsNormalized(s, NormalizationForm.FormC));
        Assert.False(UnicodeNormalizer.IsNormalized(s, NormalizationForm.FormD));
        Assert.True(UnicodeNormalizer.IsStable("plain ASCII", NormalizationForm.FormKD));
        Assert.True(UnicodeNormalizer.IsStable("日本語 текст", NormalizationForm.FormC));
        Assert.False(UnicodeNormalizer.IsStable("e\u0301", NormalizationForm.FormC));
        Assert.False(UnicodeNormalizer.IsStable("ﬁ", NormalizationForm.FormKC));
    }

    // Where .NET has ICU, its result must be ours (on the samples, which use no characters newer than ICU's Unicode version).
    [Theory]
    [MemberData(nameof(Forms))]
    public void MatchesIcu(NormalizationForm form)
    {
        Assert.SkipWhen(GlobalizationInvariant, "invariant globalization: string.Normalize does not normalize");
        foreach (string s in s_samples)
        {
            Assert.Equal(Hex(s.Normalize(form)), Hex(UnicodeNormalizer.Normalize(s, form)));
        }
    }

    // Documents the platform behavior the class exists for: no ICU, no normalization (and no exception).
    [Fact]
    public void InvariantModeStringNormalizeIsANoOp()
    {
        // The CI step "Tokenizers without ICU" sets the variable: fail rather than skip when it did not take effect.
        if (Environment.GetEnvironmentVariable("DOTNET_SYSTEM_GLOBALIZATION_INVARIANT") is "1" or "true")
        {
            Assert.True(GlobalizationInvariant, "DOTNET_SYSTEM_GLOBALIZATION_INVARIANT is set, but string.Normalize normalizes");
        }

        Assert.SkipUnless(GlobalizationInvariant, "ICU is loaded");
        Assert.Equal("é", "é".Normalize(NormalizationForm.FormC));
        Assert.Equal("é", UnicodeNormalizer.Normalize("é", NormalizationForm.FormC));
    }

    private static bool GlobalizationInvariant => "é".Normalize(NormalizationForm.FormC).Length == 2;

    private static string Parse(string column) =>
        string.Concat(column.Split(' ', StringSplitOptions.RemoveEmptyEntries)
            .Select(h => char.ConvertFromUtf32(int.Parse(h, NumberStyles.HexNumber, CultureInfo.InvariantCulture))));

    private static string Hex(string s) => string.Join(' ', s.EnumerateRunes().Select(r => r.Value.ToString("X4", CultureInfo.InvariantCulture)));
}
