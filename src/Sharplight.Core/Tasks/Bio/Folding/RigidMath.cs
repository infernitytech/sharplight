namespace Sharplight.Bio;

/// <summary>
/// Rigid transforms of the structure module (openfold's <c>rigid_utils</c>): rotations as row-major 3 × 3 matrices (9 floats) or quaternions
/// (w, x, y, z), a transform as a rotation followed by a translation, x ↦ R·x + t.
/// </summary>
internal static class RigidMath
{
    /// <summary>The rotation matrix of a (not necessarily unit) quaternion, normalized first.</summary>
    /// <param name="q">The quaternion (w, x, y, z).</param>
    /// <param name="r">The matrix (9 floats).</param>
    public static void QuaternionToRotation(ReadOnlySpan<float> q, Span<float> r)
    {
        float norm = MathF.Sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        float a = q[0] / norm;
        float b = q[1] / norm;
        float c = q[2] / norm;
        float d = q[3] / norm;
        r[0] = a * a + b * b - c * c - d * d;
        r[1] = 2 * (b * c - a * d);
        r[2] = 2 * (b * d + a * c);
        r[3] = 2 * (b * c + a * d);
        r[4] = a * a - b * b + c * c - d * d;
        r[5] = 2 * (c * d - a * b);
        r[6] = 2 * (b * d - a * c);
        r[7] = 2 * (c * d + a * b);
        r[8] = a * a - b * b - c * c + d * d;
    }

    /// <summary>
    /// <c>Rigid.compose_q_update_vec</c>: the quaternion becomes normalize(q + q ⊗ (0, u₀, u₁, u₂)) and the translation t + R·(u₃, u₄, u₅), R the
    /// rotation before the update.
    /// </summary>
    /// <param name="q">The quaternion, updated (normalized).</param>
    /// <param name="t">The translation, updated.</param>
    /// <param name="update">The six update values.</param>
    public static void ComposeUpdate(Span<float> q, Span<float> t, ReadOnlySpan<float> update)
    {
        Span<float> r = stackalloc float[9];
        QuaternionToRotation(q, r);
        Span<float> shift = stackalloc float[3];
        Apply(r, default, update.Slice(3, 3), shift);
        for (int i = 0; i < 3; i++)
        {
            t[i] += shift[i];
        }

        float v0 = update[0], v1 = update[1], v2 = update[2];
        float w = q[0] - (q[1] * v0 + q[2] * v1 + q[3] * v2);
        float x = q[1] + (q[0] * v0 + q[2] * v2 - q[3] * v1);
        float y = q[2] + (q[0] * v1 - q[1] * v2 + q[3] * v0);
        float z = q[3] + (q[0] * v2 + q[1] * v1 - q[2] * v0);
        float norm = MathF.Sqrt(w * w + x * x + y * y + z * z);
        q[0] = w / norm;
        q[1] = x / norm;
        q[2] = y / norm;
        q[3] = z / norm;
    }

    /// <summary>R·x + t (no translation when <paramref name="t"/> is empty).</summary>
    /// <param name="r">The rotation (9 floats).</param>
    /// <param name="t">The translation (3 floats) or empty.</param>
    /// <param name="x">The point.</param>
    /// <param name="y">The result (must not overlap <paramref name="x"/>).</param>
    public static void Apply(ReadOnlySpan<float> r, ReadOnlySpan<float> t, ReadOnlySpan<float> x, Span<float> y)
    {
        for (int i = 0; i < 3; i++)
        {
            y[i] = r[3 * i] * x[0] + r[3 * i + 1] * x[1] + r[3 * i + 2] * x[2] + (t.IsEmpty ? 0f : t[i]);
        }
    }

    /// <summary>Rᵀ·(x − t), the inverse transform.</summary>
    /// <param name="r">The rotation (9 floats).</param>
    /// <param name="t">The translation (3 floats).</param>
    /// <param name="x">The point.</param>
    /// <param name="y">The result (must not overlap <paramref name="x"/>).</param>
    public static void InvertApply(ReadOnlySpan<float> r, ReadOnlySpan<float> t, ReadOnlySpan<float> x, Span<float> y)
    {
        float d0 = x[0] - t[0], d1 = x[1] - t[1], d2 = x[2] - t[2];
        for (int i = 0; i < 3; i++)
        {
            y[i] = r[i] * d0 + r[3 + i] * d1 + r[6 + i] * d2;
        }
    }

    /// <summary>The composition a ∘ b: rotation R_a·R_b, translation R_a·t_b + t_a. The outputs must not overlap the inputs.</summary>
    /// <param name="ra">The first rotation.</param>
    /// <param name="ta">The first translation.</param>
    /// <param name="rb">The second rotation.</param>
    /// <param name="tb">The second translation.</param>
    /// <param name="r">The composed rotation.</param>
    /// <param name="t">The composed translation.</param>
    public static void Compose(ReadOnlySpan<float> ra, ReadOnlySpan<float> ta, ReadOnlySpan<float> rb, ReadOnlySpan<float> tb, Span<float> r, Span<float> t)
    {
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                r[3 * i + j] = ra[3 * i] * rb[j] + ra[3 * i + 1] * rb[3 + j] + ra[3 * i + 2] * rb[6 + j];
            }
        }

        Apply(ra, ta, tb, t);
    }
}
