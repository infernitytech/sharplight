namespace Sharplight.Graph.Optimization;

/// <summary>
/// Reads elementwise expressions built from one-element constants as products, affine maps and polynomials, so the pattern passes
/// recognise a formula however an exporter wrote it (<c>x · 0.5</c>, <c>x / 2</c>, <c>Scale(x, 0.5)</c>, <c>Pow(x, 3)</c> or
/// <c>x · x · x</c>, ...). Only shape-preserving scalar operations are followed; anything else ends the expression.
/// </summary>
internal static class ScalarExpressions
{
    /// <summary>Deepest node chain followed.</summary>
    private const int MaxDepth = 8;

    /// <summary>
    /// <paramref name="v"/> as <c>coefficient · Π factors</c> over a tree of <c>Mul</c>, <c>Div</c> by a constant, <c>Scale</c> without
    /// bias and <c>Neg</c> nodes; <paramref name="factors"/> receives the non-constant leaves (at most <paramref name="maxFactors"/>). Below
    /// <paramref name="v"/> the tree only continues into values read by nothing but the tree (a value also read elsewhere, such as the x
    /// of <c>x · Φ(x)</c>, is a leaf).
    /// </summary>
    /// <returns>The coefficient, or <see langword="null"/> when there are more factors.</returns>
    public static double? Product(Value v, ValueUses uses, List<Value> factors, int maxFactors)
    {
        double coefficient = 1;
        return Collect(v, 0) ? coefficient : null;

        bool Collect(Value x, int depth)
        {
            if (PatternValues.Scalar(x) is { } c)
            {
                coefficient *= c;
                return true;
            }

            var p = x.Producer;
            if (depth < MaxDepth && p is not null && p.Outputs.Length == 1 && (depth == 0 || uses.SoleReader(x) is not null))
            {
                switch (p.Op.Name)
                {
                    case "Mul":
                        return Collect(p.Inputs[0], depth + 1) && Collect(p.Inputs[1], depth + 1);
                    case "Div" when PatternValues.Scalar(p.Inputs[1]) is { } d && d != 0:
                        coefficient /= d;
                        return Collect(p.Inputs[0], depth + 1);
                    case "Scale" when PatternValues.IsPureScale(p, out double s):
                        coefficient *= s;
                        return Collect(p.Inputs[0], depth + 1);
                    case "Neg":
                        coefficient = -coefficient;
                        return Collect(p.Inputs[0], depth + 1);
                }
            }

            if (factors.Count == maxFactors)
            {
                return false;
            }

            factors.Add(x);
            return true;
        }
    }

    /// <summary>
    /// <paramref name="v"/> as <c>offset + slope · f</c> where f is the output of a node of op <paramref name="op"/> (<c>Erf</c>,
    /// <c>Tanh</c>), through additions of, subtractions of and multiplications or divisions by one-element constants, <c>Scale</c> and
    /// <c>Neg</c>.
    /// </summary>
    /// <returns>The node, offset and slope, or <see langword="null"/>.</returns>
    public static (Node Node, double Offset, double Slope)? Affine(Value v, string op)
    {
        double offset = 0;
        double slope = 1;
        for (int depth = 0; depth < MaxDepth && v.Producer is { } p && p.Outputs.Length == 1; depth++)
        {
            if (p.Op.Name == op && p.Inputs.Length == 1)
            {
                return (p, offset, slope);
            }

            // v = offset + slope · w with w = a ∘ b: rewrite in terms of the non-constant operand.
            int other;
            switch (p.Op.Name)
            {
                case "Add" when PatternValues.ScalarOperand(p, out other) is { } c:
                    offset += slope * c;
                    v = p.Inputs[other];
                    continue;
                case "Sub" when PatternValues.ScalarOperand(p, out other) is { } c:
                    if (other == 0)
                    {
                        offset -= slope * c;
                    }
                    else
                    {
                        offset += slope * c;
                        slope = -slope;
                    }

                    v = p.Inputs[other];
                    continue;
                case "Mul" when PatternValues.ScalarOperand(p, out other) is { } c:
                    slope *= c;
                    v = p.Inputs[other];
                    continue;
                case "Div" when PatternValues.ScalarOperand(p, out other) is { } c && other == 0 && c != 0:
                    slope /= c;
                    v = p.Inputs[0];
                    continue;
                case "Scale":
                    offset += slope * p.Attributes.Get("bias", 0f);
                    slope *= p.Attributes.Get("scale", 1f);
                    v = p.Inputs[0];
                    continue;
                case "Neg":
                    slope = -slope;
                    v = p.Inputs[0];
                    continue;
            }

            break;
        }

        return null;
    }

    /// <summary>
    /// <paramref name="v"/> as a polynomial of degree at most 3 in <paramref name="x"/> (coefficients by degree), through <c>Add</c>,
    /// <c>Sub</c>, <c>Mul</c>, <c>Div</c> by a constant, <c>Scale</c>, <c>Neg</c>, <c>Square</c> and <c>Pow</c> by 2 or 3.
    /// </summary>
    /// <returns>The four coefficients, or <see langword="null"/> when <paramref name="v"/> is no such polynomial.</returns>
    public static double[]? Polynomial(Value v, Value x) => Polynomial(v, x, 0);

    private static double[]? Polynomial(Value v, Value x, int depth)
    {
        if (v == x)
        {
            return [0, 1, 0, 0];
        }

        if (PatternValues.Scalar(v) is { } c)
        {
            return [c, 0, 0, 0];
        }

        if (depth >= MaxDepth || v.Producer is not { } p || p.Outputs.Length != 1)
        {
            return null;
        }

        double[]? Operand(int i) => Polynomial(p.Inputs[i], x, depth + 1);
        switch (p.Op.Name)
        {
            case "Add" when Operand(0) is { } a && Operand(1) is { } b:
                return [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
            case "Sub" when Operand(0) is { } a && Operand(1) is { } b:
                return [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
            case "Mul" when Operand(0) is { } a && Operand(1) is { } b:
                return Times(a, b);
            case "Div" when PatternValues.Scalar(p.Inputs[1]) is { } d && d != 0 && Operand(0) is { } a:
                return [a[0] / d, a[1] / d, a[2] / d, a[3] / d];
            case "Scale" when Operand(0) is { } a:
            {
                double s = p.Attributes.Get("scale", 1f);
                return [a[0] * s + p.Attributes.Get("bias", 0f), a[1] * s, a[2] * s, a[3] * s];
            }
            case "Neg" when Operand(0) is { } a:
                return [-a[0], -a[1], -a[2], -a[3]];
            case "Square" when Operand(0) is { } a:
                return Times(a, a);
            case "Pow" when PatternValues.Scalar(p.Inputs[1]) is { } e && Operand(0) is { } a:
                return e == 2 ? Times(a, a) : e == 3 && Times(a, a) is { } a2 ? Times(a2, a) : null;
            default:
                return null;
        }
    }

    /// <summary>The product of two polynomials, or <see langword="null"/> when its degree exceeds 3.</summary>
    private static double[]? Times(double[] a, double[] b)
    {
        var r = new double[4];
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                double t = a[i] * b[j];
                if (t == 0)
                {
                    continue;
                }

                if (i + j > 3)
                {
                    return null;
                }

                r[i + j] += t;
            }
        }

        return r;
    }
}
