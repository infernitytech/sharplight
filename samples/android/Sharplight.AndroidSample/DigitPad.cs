using Android.Content;
using Android.Graphics;
using Android.Views;

namespace Sharplight.AndroidSample;

/// <summary>
/// A square to draw a digit on with a finger (white on black, as MNIST). <see cref="ToPixels"/> crops the ink, fits it into a 20×20 box in
/// the middle of a 28×28 image (MNIST's own preprocessing) and returns the values 0-1.
/// </summary>
internal sealed class DigitPad : View
{
    private const int Size = 280;

    private readonly Bitmap bitmap = Bitmap.CreateBitmap(Size, Size, Bitmap.Config.Argb8888!)!;
    private readonly Canvas canvas;
    private readonly Paint ink = new() { Color = Color.White, StrokeWidth = 24, AntiAlias = true, StrokeCap = Paint.Cap.Round, StrokeJoin = Paint.Join.Round };
    private readonly Paint frame = new() { Color = Color.Gray, StrokeWidth = 2 };
    private float lastX;
    private float lastY;

    /// <summary>Creates an empty pad.</summary>
    /// <param name="context">The activity.</param>
    public DigitPad(Context context)
        : base(context)
    {
        ink.SetStyle(Paint.Style.Stroke);
        frame.SetStyle(Paint.Style.Stroke);
        canvas = new Canvas(bitmap);
        Clear();
    }

    /// <summary>Erases the drawing.</summary>
    public void Clear()
    {
        canvas.DrawColor(Color.Black);
        Invalidate();
    }

    /// <summary>Draws a fixed 7 (the self-test's input; the same strokes as the desktop check of the classifier).</summary>
    public void DrawSample()
    {
        Clear();
        using var path = new Android.Graphics.Path();
        path.MoveTo(70, 60);
        path.LineTo(210, 60);
        path.LineTo(120, 230);
        canvas.DrawPath(path, ink);
        Invalidate();
    }

    /// <summary>The drawing as the classifier's input.</summary>
    /// <returns>28 × 28 values, row by row, 0-1; all zeros when nothing is drawn.</returns>
    public float[] ToPixels()
    {
        var pixels = new int[Size * Size];
        bitmap.GetPixels(pixels, 0, Size, 0, 0, Size, Size);
        int left = Size, top = Size, right = -1, bottom = -1;
        for (int y = 0; y < Size; y++)
        {
            for (int x = 0; x < Size; x++)
            {
                if ((pixels[y * Size + x] & 0xFF) > 0)
                {
                    left = Math.Min(left, x);
                    right = Math.Max(right, x);
                    top = Math.Min(top, y);
                    bottom = Math.Max(bottom, y);
                }
            }
        }

        var result = new float[DigitClassifier.Side * DigitClassifier.Side];
        if (right < 0)
        {
            return result;
        }

        // The ink's box scaled to 20 pixels on its longer side, centred in 28 × 28 (drawn at 10x, then filtered down).
        int width = right - left + 1, height = bottom - top + 1;
        float scale = 200f / Math.Max(width, height);
        float boxWidth = width * scale, boxHeight = height * scale;
        using var centred = Bitmap.CreateBitmap(Size, Size, Bitmap.Config.Argb8888!)!;
        using (var target = new Canvas(centred))
        {
            target.DrawColor(Color.Black);
            using var filter = new Paint { FilterBitmap = true, AntiAlias = true };
            var destination = new RectF((Size - boxWidth) / 2, (Size - boxHeight) / 2, (Size + boxWidth) / 2, (Size + boxHeight) / 2);
            target.DrawBitmap(bitmap, new Rect(left, top, right + 1, bottom + 1), destination, filter);
        }

        using var small = Bitmap.CreateScaledBitmap(centred, DigitClassifier.Side, DigitClassifier.Side, true)!;
        var smallPixels = new int[result.Length];
        small.GetPixels(smallPixels, 0, DigitClassifier.Side, 0, 0, DigitClassifier.Side, DigitClassifier.Side);
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = (smallPixels[i] & 0xFF) / 255f;
        }

        return result;
    }

    /// <inheritdoc/>
    protected override void OnMeasure(int widthMeasureSpec, int heightMeasureSpec)
    {
        int side = Math.Min(MeasureSpec.GetSize(widthMeasureSpec), (int)(280 * Resources!.DisplayMetrics!.Density));
        SetMeasuredDimension(side, side);
    }

    /// <inheritdoc/>
    protected override void OnDraw(Canvas canvas)
    {
        base.OnDraw(canvas);
        canvas.DrawBitmap(bitmap, null, new Rect(0, 0, Width, Height), null);
        canvas.DrawRect(1, 1, Width - 1, Height - 1, frame);
    }

    /// <inheritdoc/>
    public override bool OnTouchEvent(MotionEvent? e)
    {
        if (e is null || Width == 0)
        {
            return false;
        }

        float x = e.GetX() * Size / Width, y = e.GetY() * Size / Height;
        switch (e.Action)
        {
            case MotionEventActions.Down:
                canvas.DrawPoint(x, y, ink);
                break;
            case MotionEventActions.Move:
                canvas.DrawLine(lastX, lastY, x, y, ink);
                break;
            default:
                break;
        }

        lastX = x;
        lastY = y;
        Invalidate();
        return true;
    }
}
