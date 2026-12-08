using Sharplight.Bio;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// ESMFold's structure module (<c>Bio.StructureModule</c>: AlphaFold's Algorithm 20 as transformers' <c>EsmFoldStructureModule</c>) as graph ops behind
/// the trunk in <see cref="FoldingTrunkGraph"/> (#1951), so the pair representation it reads never leaves the device. Over P (padded) residues:
/// <list type="bullet">
/// <item>Frames are a quaternion [P, 4] and a translation [P, 3, 1]; the rotation [P, 3, 3] is the quaternion's outer product [P, 16] times a
/// constant [16, 9] over |q|², the quaternion update q + q ⊗ (0, u) the outer product of q and u [P, 12] times a constant [12, 4].</item>
/// <item>The invariant point attention's logits of all heads are one batched product of augmented features: [q·√(1/3d) | w_h·q_p] against
/// [k | k_p] gives the scalar term and the w_h·q_p·k_p part of −½ w_h ‖q_p − k_p‖²; −½ w_h ‖k_p‖² is a per-key row, −½ w_h ‖q_p‖² drops in
/// the softmax. The pair bias √(1/3)·linear_b(z) plus the padded keys' bias is one [h, P, P] tensor for every block. The attention weights
/// [h, P, P] are materialized: [v | v_p] are attended by one product, the pair rows by one [h, P] · [P, C_z] product per residue.</item>
/// <item>The angle network and the atoms run on the last block only; the per-residue-type tables (default group frames, the group and
/// literature position of every atom14 slot) are inputs the host fills from the residue types (<see cref="ResidueTables"/>), the group of
/// each atom selected by a one-hot product.</item>
/// </list>
/// Padded residues are keys nobody attends to (the key bias) and have no atoms (zero literature positions).
/// </summary>
internal static class FoldingStructureGraph
{
    /// <summary>Rigid groups per residue (backbone, ω, φ, ψ, χ1-χ4).</summary>
    public const int Groups = 8;

    /// <summary>Atom slots per residue.</summary>
    public const int Atoms14 = 14;

    /// <summary>Torsion angles of the angle network.</summary>
    public const int Angles = 7;

    private const float NormEps = 1e-5f;

    /// <summary>
    /// The per-residue tables of <paramref name="restypes"/> padded to <paramref name="length"/> rows (zeros beyond the residues): the default
    /// frames of the rigid groups [P, 8, 3, 4] (rotation | translation), the rigid group of every atom14 slot one-hot [P, 14, 8] and every
    /// slot's literature position in homogeneous coordinates times its mask [P, 14, 1, 4].
    /// </summary>
    /// <param name="restypes">The residue types (AlphaFold order, 20 = unknown).</param>
    /// <param name="length">P.</param>
    public static (float[] Frames, float[] AtomGroups, float[] AtomPositions) ResidueTables(int[] restypes, int length)
    {
        var frames = new float[(long)length * Groups * 12];
        var groups = new float[(long)length * Atoms14 * Groups];
        var positions = new float[(long)length * Atoms14 * 4];
        for (int i = 0; i < restypes.Length; i++)
        {
            int type = restypes[i];
            for (int g = 0; g < Groups; g++)
            {
                // The top three rows of the 4 x 4 frame.
                ResidueConstants.DefaultFrames.AsSpan(((type * Groups) + g) * 16, 12).CopyTo(frames.AsSpan(((i * Groups) + g) * 12, 12));
            }

            for (int a = 0; a < Atoms14; a++)
            {
                int at = (type * Atoms14) + a;
                float mask = ResidueConstants.Atom14Mask[at];
                groups[(((i * Atoms14) + a) * Groups) + ResidueConstants.Atom14ToRigidGroup[at]] = 1f;
                var position = positions.AsSpan(((i * Atoms14) + a) * 4, 4);
                for (int e = 0; e < 3; e++)
                {
                    position[e] = ResidueConstants.Atom14RigidGroupPositions[(at * 3) + e] * mask;
                }

                position[3] = mask;
            }
        }

        return (frames, groups, positions);
    }

    /// <summary>Adds the module's ops.</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="module">The module's weight prefix (<c>esmfold.trunk.structure_module</c>).</param>
    /// <param name="config">The folding hyper-parameters.</param>
    /// <param name="p">P.</param>
    /// <param name="single">The single representation [P, C_s] (through <c>trunk2sm_s</c>).</param>
    /// <param name="pair">The normed pair representation [P·P, C_z].</param>
    /// <param name="pairBias">The pair bias <c>linear_b</c> [P·P, H].</param>
    /// <param name="keyBias">The padded keys' bias [P].</param>
    /// <param name="frames">The default group frames [P, 8, 3, 4].</param>
    /// <param name="atomGroups">The one-hot group of every atom14 slot [P, 14, 8].</param>
    /// <param name="atomPositions">The literature positions [P, 14, 1, 4].</param>
    /// <returns>The last block's atom14 positions [P, 42] (Å) and state [P, C_s].</returns>
    public static (Value Atoms, Value State) Build(GraphBuilder b, string module, EsmFoldConfig config, long p, Value single, Value pair, Value pairBias,
        Value keyBias, Value frames, Value atomGroups, Value atomPositions)
        => new Module(b, module, config, p).Run(single, pair, pairBias, keyBias, frames, atomGroups, atomPositions);

    // The constant [16, 9] with R = (q ⊗ q) · C / |q|² (RigidMath.QuaternionToRotation).
    private static float[] RotationTerms()
    {
        var c = new float[16 * 9];
        void Term(int r, int i, int j, float sign)
        {
            c[(((i * 4) + j) * 9) + r] += sign;
        }

        void Pair(int r, int i, int j, float sign)
        {
            Term(r, i, j, sign);
            Term(r, j, i, sign);
        }

        float[][] diagonal = [[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]];
        for (int k = 0; k < 3; k++)
        {
            for (int e = 0; e < 4; e++)
            {
                Term(4 * k, e, e, diagonal[k][e]);
            }
        }

        Pair(1, 1, 2, 1);
        Pair(1, 0, 3, -1);
        Pair(2, 1, 3, 1);
        Pair(2, 0, 2, 1);
        Pair(3, 1, 2, 1);
        Pair(3, 0, 3, 1);
        Pair(5, 2, 3, 1);
        Pair(5, 0, 1, -1);
        Pair(6, 1, 3, 1);
        Pair(6, 0, 2, -1);
        Pair(7, 2, 3, 1);
        Pair(7, 0, 1, 1);
        return c;
    }

    // The constant [12, 4] with q ⊗ (0, v) = (q ⊗ v) · U (RigidMath.ComposeUpdate): row 3i + j holds the terms of q_i v_j.
    private static float[] UpdateTerms()
    {
        var u = new float[12 * 4];
        void Term(int i, int j, int k, float sign)
        {
            u[(((i * 3) + j) * 4) + k] = sign;
        }

        Term(1, 0, 0, -1);
        Term(2, 1, 0, -1);
        Term(3, 2, 0, -1);
        Term(0, 0, 1, 1);
        Term(2, 2, 1, 1);
        Term(3, 1, 1, -1);
        Term(0, 1, 2, 1);
        Term(1, 2, 2, -1);
        Term(3, 0, 2, 1);
        Term(0, 2, 3, 1);
        Term(1, 1, 3, 1);
        Term(2, 0, 3, -1);
        return u;
    }

    private sealed class Module(GraphBuilder b, string m, EsmFoldConfig config, long p)
    {
        private readonly int _h = config.IpaHeads;
        private readonly int _d = config.IpaDim;
        private readonly int _pq = config.QkPoints;
        private readonly int _pv = config.VPoints;
        private Value _rotationTerms = null!;
        private Value _updateTerms = null!;
        private Value _translationColumn = null!;

        public (Value Atoms, Value State) Run(Value single, Value pair, Value pairBias, Value keyBias, Value frames, Value atomGroups, Value atomPositions)
        {
            _rotationTerms = b.Constant("structure_rotation_terms", new Shape(16, 9), RotationTerms());
            _updateTerms = b.Constant("structure_update_terms", new Shape(12, 4), UpdateTerms());
            _translationColumn = b.Constant("structure_translation_column", new Shape(1, 4), [0f, 0f, 0f, 1f]);
            var identity = new float[p * 4];
            for (long i = 0; i < p; i++)
            {
                identity[i * 4] = 1f;
            }

            Value s, initial, bias, z, pointWeights;
            Value q = b.Constant("structure_identity_quaternions", new Shape(p, 4), identity);
            Value t = b.Constant("structure_zero_translations", new Shape(p, 3, 1), new float[p * 3]);
            using (b.Group("structure_in"))
            {
                initial = b.LayerNormModule(single, m + ".layer_norm_s", NormEps);
                s = b.LinearModule(initial, m + ".linear_in");
                // √(1/3)·linear_b(z) [h, i, j] plus the padded keys' bias, the same in every block.
                long cz = pair.Shape[1].Fixed;
                z = b.Reshape(pair, p, p, cz);
                bias = b.Contiguous(b.Permute(b.Reshape(pairBias, p, p, _h), 2, 0, 1));
                bias = b.Add(b.Scale(bias, MathF.Sqrt(1f / 3f)), keyBias);
                // softplus(head_weights) · √(1 / (3 · qk_points · 9 / 2)) per head [h, 1, 1].
                float factor = MathF.Sqrt(1f / (3f * (_pq * 9f / 2f)));
                pointWeights = b.Reshape(b.Scale(b.Softplus(b.Weight(m + ".ipa.head_weights")), factor), _h, 1, 1);
            }

            Value atoms = null!;
            for (int block = 0; block < config.StructureBlocks; block++)
            {
                using var group = b.Group($"structure{block}");
                var r = Rotation(q);
                s = b.Add(s, Ipa(s, z, bias, pointWeights, r, t));
                s = b.LayerNormModule(s, m + ".layer_norm_ipa", NormEps);
                for (int l = 0; l < config.TransitionLayers; l++)
                {
                    string layer = $"{m}.transition.layers.{l}";
                    var hidden = b.Unary("Relu", b.LinearModule(s, layer + ".linear_1"));
                    hidden = b.Unary("Relu", b.LinearModule(hidden, layer + ".linear_2"));
                    s = b.Add(s, b.LinearModule(hidden, layer + ".linear_3"));
                }

                s = b.LayerNormModule(s, m + ".transition.layer_norm", NormEps);
                // Rigid.compose_q_update_vec: t += R·u[3..6], q = normalize(q + q ⊗ (0, u[0..3])), R the rotation before the update.
                var update = b.LinearModule(s, m + ".bb_update.linear");                                                  // [P, 6]
                t = b.Add(t, b.Emit1("BatchMatMul", [r, b.Reshape(b.Slice(update, 1, 3, 3), p, 3, 1)]));
                var outer = b.Reshape(b.Mul(b.Reshape(q, p, 4, 1), b.Reshape(b.Slice(update, 1, 0, 3), p, 1, 3)), p, 12);
                q = b.Add(q, b.Emit1("BatchMatMul", [outer, _updateTerms]));
                q = b.Mul(q, b.Unary("Rsqrt", SumOfSquares(q)));
                if (block == config.StructureBlocks - 1)
                {
                    atoms = Atoms(AngleNet(s, initial), q, t, frames, atomGroups, atomPositions);
                }
            }

            return (atoms, s);
        }

        // Σ x² over the last axis, [..., 1].
        private Value SumOfSquares(Value x) => b.Emit1("ReduceSum", [b.Unary("Square", x)]);

        // The rotation [P, 3, 3] of the (not necessarily unit) quaternions [P, 4].
        private Value Rotation(Value q)
        {
            var outer = b.Reshape(b.Mul(b.Reshape(q, p, 4, 1), b.Reshape(q, p, 1, 4)), p, 16);
            var r = b.Binary("Div", b.Emit1("BatchMatMul", [outer, _rotationTerms]), SumOfSquares(q));
            return b.Reshape(r, p, 3, 3);
        }

        // The invariant point attention's update [P, C_s] (InvariantPointAttention.Run).
        private Value Ipa(Value s, Value z, Value bias, Value pointWeights, Value r, Value t)
        {
            int h = _h, d = _d, pq = _pq, pv = _pv;
            string ipa = m + ".ipa";
            var q = b.Reshape(b.LinearModule(s, ipa + ".linear_q"), p, h, d);
            var kv = b.Reshape(b.LinearModule(s, ipa + ".linear_kv"), p, h, 2 * d);
            Value Heads(Value x) => b.Contiguous(b.Permute(x, 1, 0, 2));                                                   // [P, h, c] → [h, P, c]
            // Points [P, 3, h, n] in the global frame → [h, P, 3·n] (features coordinate-major).
            Value PointHeads(Value x, long n) => b.Reshape(b.Contiguous(b.Permute(x, 2, 0, 1, 3)), h, p, 3 * n);
            var queryPoints = b.Reshape(GlobalPoints(b.LinearModule(s, ipa + ".linear_q_points"), h * pq, r, t), p, 3, h, pq);
            var keyValuePoints = b.Reshape(GlobalPoints(b.LinearModule(s, ipa + ".linear_kv_points"), h * (pq + pv), r, t), p, 3, h, pq + pv);
            var qp = PointHeads(queryPoints, pq);
            var kp = PointHeads(b.Slice(keyValuePoints, 3, 0, pq), pq);
            var vp = PointHeads(b.Slice(keyValuePoints, 3, pq, pv), pv);

            var queries = b.Concat(2, Heads(b.Scale(q, MathF.Sqrt(1f / (3f * d)))), b.Mul(qp, pointWeights));               // [h, P, d + 3pq]
            var keys = b.Concat(2, Heads(b.Slice(kv, 2, 0, d)), kp);
            var keyTerm = b.Reshape(b.Mul(SumOfSquares(kp), b.Scale(pointWeights, -0.5f)), h, 1, p);                        // −½ w_h ‖k_p‖²
            var logits = b.Add(b.Add(b.Emit1("BatchMatMul", [queries, keys], Attributes.From(("trans_b", true))), bias), keyTerm);
            var weights = b.Emit1("Softmax", [logits]);                                                                     // [h, i, j]

            var values = b.Concat(2, Heads(b.Slice(kv, 2, d, d)), vp);                                                     // [h, P, d + 3pv]
            var attended = b.Emit1("BatchMatMul", [weights, values]);
            var scalars = b.Reshape(b.Contiguous(b.Permute(b.Slice(attended, 2, 0, d), 1, 0, 2)), p, h * d);
            // The attended value points back in the query's frame: Rᵀ·(x − t), [P, 3, h·pv] (x, y, z blocks of index head·pv + point).
            var points = b.Contiguous(b.Permute(b.Reshape(b.Contiguous(b.Slice(attended, 2, d, 3 * pv)), h, p, 3, pv), 1, 2, 0, 3));
            points = b.Sub(b.Reshape(points, p, 3, h * pv), t);
            var local = b.Emit1("BatchMatMul", [r, points], Attributes.From(("trans_a", true)));
            var squares = b.Unary("Square", local);
            var norms = b.Add(b.Add(b.Slice(squares, 1, 0, 1), b.Slice(squares, 1, 1, 1)), b.Slice(squares, 1, 2, 1));
            norms = b.Reshape(b.Unary("Sqrt", b.Scale(norms, 1f, config.Epsilon)), p, h * pv);
            // The attended pair rows: per residue i, [h, j] · z[i] [j, C_z].
            long cz = z.Shape[2].Fixed;
            var pairRows = b.Reshape(b.Emit1("BatchMatMul", [b.Contiguous(b.Permute(weights, 1, 0, 2)), z]), p, h * cz);
            var features = b.Concat(1, scalars, b.Reshape(local, p, 3 * h * pv), norms, pairRows);
            return b.LinearModule(features, ipa + ".linear_out");
        }

        // A projection [P, 3·n] split into thirds x, y, z (transformers' layout), mapped into the residues' frames: R·x + t, [P, 3, n].
        private Value GlobalPoints(Value projected, long n, Value r, Value t)
            => b.Add(b.Emit1("BatchMatMul", [r, b.Reshape(projected, p, 3, n)]), t);

        // The angle network: seven normalized (sin, cos) pairs per residue [P, 7, 2] (StructureModule.Angles).
        private Value AngleNet(Value s, Value initial)
        {
            string resnet = m + ".angle_resnet";
            var a = b.Add(b.LinearModule(b.Unary("Relu", s), resnet + ".linear_in"), b.LinearModule(b.Unary("Relu", initial), resnet + ".linear_initial"));
            for (int l = 0; l < config.ResnetBlocks; l++)
            {
                var hidden = b.LinearModule(b.Unary("Relu", a), $"{resnet}.layers.{l}.linear_1");
                a = b.Add(a, b.LinearModule(b.Unary("Relu", hidden), $"{resnet}.layers.{l}.linear_2"));
            }

            var angles = b.Reshape(b.LinearModule(b.Unary("Relu", a), resnet + ".linear_out"), p, Angles, 2);
            var floor = b.Constant("structure_angle_epsilon", new Shape(1), [config.Epsilon]);
            return b.Binary("Div", angles, b.Unary("Sqrt", b.Binary("Max", SumOfSquares(angles), floor)));
        }

        // a ∘ b of frames [..., 3, 4] (rotation | translation): R_a·[R_b | t_b] + [0 | t_a].
        private Value Compose(Value first, Value second)
            => b.Add(b.Emit1("BatchMatMul", [b.Slice(first, first.Shape.Rank - 1, 0, 3), second]),
                b.Mul(b.Slice(first, first.Shape.Rank - 1, 3, 1), _translationColumn));

        // torsion_angles_to_frames + frames_and_literature_positions_to_atom14_pos (StructureModule.Atoms): [P, 42] in Å.
        private Value Atoms(Value angles, Value q, Value t, Value frames, Value atomGroups, Value atomPositions)
        {
            // Group g ≥ 1: default frame ∘ rotation about x by its angle — columns 1 / 2 become cos·c₁ + sin·c₂ / cos·c₂ − sin·c₁.
            var sin = b.Reshape(b.Slice(angles, 2, 0, 1), p, Angles, 1, 1);
            var cos = b.Reshape(b.Slice(angles, 2, 1, 1), p, Angles, 1, 1);
            var rotated = b.Slice(frames, 1, 1, Angles);                                                                    // [P, 7, 3, 4]
            Value Column(int c) => b.Slice(rotated, 3, c, 1);
            rotated = b.Concat(3, Column(0), b.Add(b.Mul(Column(1), cos), b.Mul(Column(2), sin)), b.Sub(b.Mul(Column(2), cos), b.Mul(Column(1), sin)),
                Column(3));
            var local = b.Concat(1, b.Slice(frames, 1, 0, 1), rotated);                                                    // [P, 8, 3, 4]
            // χ2..χ4 chain onto χ1's frame (groups 5..7 onto 4).
            var chained = new List<Value> { b.Slice(local, 1, 0, 5) };
            var previous = b.Slice(local, 1, 4, 1);
            for (int g = 5; g < Groups; g++)
            {
                previous = Compose(previous, b.Slice(local, 1, g, 1));
                chained.Add(previous);
            }

            local = b.Concat(1, [.. chained]);
            var backbone = b.Reshape(b.Concat(2, Rotation(q), b.Scale(t, config.TranslationScale)), p, 1, 3, 4);
            var global = Compose(backbone, local);                                                                          // [P, 8, 3, 4]
            var atomFrames = b.Reshape(b.Emit1("BatchMatMul", [atomGroups, b.Reshape(global, p, Groups, 12)]), p, Atoms14, 3, 4);
            return b.Reshape(b.Emit1("ReduceSum", [b.Mul(atomFrames, atomPositions)]), p, Atoms14 * 3);
        }
    }
}
