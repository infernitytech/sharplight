using Sharplight.Architectures;

namespace Sharplight.Vision.Tests;

/// <summary>
/// MiniCPM-V 4.7's canvas resampling of the overview, round(torch.linspace(0, canvas − 1, count)): torch computes it in float32, which differs
/// from the exact value rounded half to even for some sizes (canvas 48, count 23: entry 11 is 23 in torch, 23.5 → 24 exactly). Expected values
/// from torch 2.x.
/// </summary>
public class MiniCpmVCanvasPositionTests
{
    [Theory]
    [InlineData(16, 11, "0,2,3,4,6,8,9,10,12,14,15")]
    [InlineData(48, 23, "0,2,4,6,9,11,13,15,17,19,21,23,26,28,30,32,34,36,38,41,43,45,47")]
    [InlineData(54, 27, "0,2,4,6,8,10,12,14,16,18,20,22,24,27,29,31,33,35,37,39,41,43,45,47,49,51,53")]
    [InlineData(59, 45, "0,1,3,4,5,7,8,9,11,12,13,15,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,47,49,50,51,53,54,55,57,58")]
    [InlineData(58, 43, "0,1,3,4,5,7,8,10,11,12,14,15,16,18,19,20,22,23,24,26,27,29,30,31,33,34,35,37,38,39,41,42,43,45,46,48,49,50,52,53,54,56,57")]
    [InlineData(8, 1, "0")]
    [InlineData(6, 6, "0,1,2,3,4,5")]
    public void Linspace_rounds_like_torch(int canvas, int count, string expected)
    {
        var values = Enumerable.Range(0, count).Select(i => MiniCpmVCanvasPositions.Linspace(i, count, canvas));
        Assert.Equal(expected, string.Join(",", values));
    }
}
