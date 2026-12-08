using Sharplight.Models;

namespace Sharplight.Bio;

/// <summary>
/// AlphaFold's structure module as ESMFold runs it (Algorithm 20; transformers' <c>EsmFoldStructureModule</c>): from identity frames, the same block
/// runs <see cref="EsmFoldConfig.StructureBlocks"/> times — invariant point attention, a transition, a quaternion update of the backbone frames — and
/// the angle network turns the single representation into seven torsion angles, which place the side-chain frames and, with the literature atom
/// positions of <see cref="ResidueConstants"/>, the 14 atoms of every residue. Only the last block's atoms and state are kept (the outputs the
/// recycling, the PDB and the pLDDT head read).
/// </summary>
internal sealed class StructureModule
{
    private const int Groups = 8;
    private const int Atoms14 = 14;

    private readonly EsmFoldConfig _config;
    private readonly FoldingLayerNorm _normS;
    private readonly FoldingLayerNorm _normZ;
    private readonly FoldingLinear _inputProjection;
    private readonly InvariantPointAttention _ipa;
    private readonly FoldingLayerNorm _normIpa;
    private readonly FoldingLinear[][] _transition;   // per layer: linear_1, linear_2, linear_3
    private readonly FoldingLayerNorm _normTransition;
    private readonly FoldingLinear _backboneUpdate;
    private readonly FoldingLinear _angleIn;
    private readonly FoldingLinear _angleInitial;
    private readonly FoldingLinear[][] _angleBlocks;  // per block: linear_1, linear_2
    private readonly FoldingLinear _angleOut;

    /// <summary>Reads the module's weights.</summary>
    /// <param name="weights">The model's weights.</param>
    /// <param name="module">The module name (<c>esmfold.trunk.structure_module</c>).</param>
    /// <param name="config">The folding hyper-parameters.</param>
    public StructureModule(IReadOnlyDictionary<string, WeightInfo> weights, string module, EsmFoldConfig config)
    {
        _config = config;
        _normS = FoldingLayerNorm.Read(weights, module + ".layer_norm_s");
        _normZ = FoldingLayerNorm.Read(weights, module + ".layer_norm_z");
        _inputProjection = FoldingLinear.Read(weights, module + ".linear_in");
        _ipa = new InvariantPointAttention(weights, module + ".ipa", config);
        _normIpa = FoldingLayerNorm.Read(weights, module + ".layer_norm_ipa");
        _transition = [.. Enumerable.Range(0, config.TransitionLayers).Select(l => new[]
        {
            FoldingLinear.Read(weights, $"{module}.transition.layers.{l}.linear_1"),
            FoldingLinear.Read(weights, $"{module}.transition.layers.{l}.linear_2"),
            FoldingLinear.Read(weights, $"{module}.transition.layers.{l}.linear_3"),
        })];
        _normTransition = FoldingLayerNorm.Read(weights, module + ".transition.layer_norm");
        _backboneUpdate = FoldingLinear.Read(weights, module + ".bb_update.linear");
        _angleIn = FoldingLinear.Read(weights, module + ".angle_resnet.linear_in");
        _angleInitial = FoldingLinear.Read(weights, module + ".angle_resnet.linear_initial");
        _angleBlocks = [.. Enumerable.Range(0, config.ResnetBlocks).Select(l => new[]
        {
            FoldingLinear.Read(weights, $"{module}.angle_resnet.layers.{l}.linear_1"),
            FoldingLinear.Read(weights, $"{module}.angle_resnet.layers.{l}.linear_2"),
        })];
        _angleOut = FoldingLinear.Read(weights, module + ".angle_resnet.linear_out");
    }

    /// <summary>
    /// The module's inputs from the pair representation that stay constant over its blocks: <c>layer_norm_z</c> of it and the invariant point
    /// attention's pair bias (on GPUs the trunk graph computes both, <c>FoldingTrunkGraph</c>).
    /// </summary>
    /// <param name="pair">The pair representation [L, L, C_z] (through <c>trunk2sm_z</c>).</param>
    /// <param name="n">L.</param>
    /// <returns>The normed pair [L, L, C_z] and the pair bias [L, L, H].</returns>
    public (float[] Pair, float[] PairBias) PairInputs(float[] pair, int n)
    {
        var z = _normZ.Apply(pair, n * n);
        return (z, _ipa.PairBias(z, n));
    }

    /// <summary>Runs the module.</summary>
    /// <param name="single">The single representation [L, C_s] (the trunk's state through <c>trunk2sm_s</c>).</param>
    /// <param name="pair">The normed pair representation [L, L, C_z] (<see cref="PairInputs"/>).</param>
    /// <param name="pairBias">The pair bias [L, L, H] (<see cref="PairInputs"/>).</param>
    /// <param name="restypes">The residue types (AlphaFold order, 20 = unknown).</param>
    /// <returns>The last block's 14 atom positions per residue [L, 14, 3] (Å) and state [L, C_s].</returns>
    public (float[] Atom14, float[] State) Run(float[] single, float[] pair, float[] pairBias, int[] restypes)
    {
        int n = restypes.Length;
        var initial = _normS.Apply(single, n);
        var z = pair;
        var s = _inputProjection.Apply(initial, n);
        var quaternions = new float[n * 4];
        var translations = new float[n * 3];
        var rotations = new float[n * 9];
        for (int i = 0; i < n; i++)
        {
            quaternions[i * 4] = 1f;
        }

        float[] atoms = [];
        for (int block = 0; block < _config.StructureBlocks; block++)
        {
            for (int i = 0; i < n; i++)
            {
                RigidMath.QuaternionToRotation(quaternions.AsSpan(i * 4, 4), rotations.AsSpan(i * 9, 9));
            }

            FoldingMath.Add(_ipa.Run(s, z, pairBias, rotations, translations, n), s);
            _normIpa.Apply(s, s, n);
            foreach (var layer in _transition)
            {
                var h = layer[0].Apply(s, n);
                FoldingMath.Relu(h);
                h = layer[1].Apply(h, n);
                FoldingMath.Relu(h);
                FoldingMath.Add(layer[2].Apply(h, n), s);
            }

            _normTransition.Apply(s, s, n);
            var update = _backboneUpdate.Apply(s, n);
            for (int i = 0; i < n; i++)
            {
                RigidMath.ComposeUpdate(quaternions.AsSpan(i * 4, 4), translations.AsSpan(i * 3, 3), update.AsSpan(i * 6, 6));
            }

            // Only the last block's atoms are read (the earlier blocks' feed nothing forward).
            if (block == _config.StructureBlocks - 1)
            {
                atoms = Atoms(Angles(s, initial, n), quaternions, translations, restypes);
            }
        }

        return (atoms, s);
    }

    // The angle network: seven (sin, cos) pairs per residue, normalized, [L, 7, 2].
    private float[] Angles(float[] s, float[] initial, int n)
    {
        var a0 = (float[])initial.Clone();
        FoldingMath.Relu(a0);
        var a = (float[])s.Clone();
        FoldingMath.Relu(a);
        a = _angleIn.Apply(a, n);
        FoldingMath.Add(_angleInitial.Apply(a0, n), a);
        foreach (var block in _angleBlocks)
        {
            var h = (float[])a.Clone();
            FoldingMath.Relu(h);
            h = block[0].Apply(h, n);
            FoldingMath.Relu(h);
            FoldingMath.Add(block[1].Apply(h, n), a);
        }

        FoldingMath.Relu(a);
        var angles = _angleOut.Apply(a, n);
        for (int e = 0; e < angles.Length; e += 2)
        {
            float norm = MathF.Sqrt(Math.Max(angles[e] * angles[e] + angles[e + 1] * angles[e + 1], _config.Epsilon));
            angles[e] /= norm;
            angles[e + 1] /= norm;
        }

        return angles;
    }

    // torsion_angles_to_frames + frames_and_literature_positions_to_atom14_pos on the backbone frames with Å translations.
    private float[] Atoms(float[] angles, float[] quaternions, float[] translations, int[] restypes)
    {
        int n = restypes.Length;
        int angleCount = angles.Length / (2 * n);
        var atoms = new float[n * Atoms14 * 3];
        Span<float> backboneR = stackalloc float[9];
        Span<float> backboneT = stackalloc float[3];
        Span<float> rotation = stackalloc float[9];
        Span<float> local = stackalloc float[Groups * 12];   // per group: rotation (9), translation (3) relative to the backbone
        Span<float> global = stackalloc float[Groups * 12];
        Span<float> tmpR = stackalloc float[9];
        Span<float> tmpT = stackalloc float[3];
        Span<float> defaultR = stackalloc float[9];
        Span<float> defaultT = stackalloc float[3];
        ReadOnlySpan<float> origin = [0f, 0f, 0f];
        for (int i = 0; i < n; i++)
        {
            int type = restypes[i];
            RigidMath.QuaternionToRotation(quaternions.AsSpan(i * 4, 4), backboneR);
            for (int e = 0; e < 3; e++)
            {
                backboneT[e] = translations[i * 3 + e] * _config.TranslationScale;
            }

            // Group g: default frame ∘ rotation about x by its angle (the backbone group's angle is (sin, cos) = (0, 1)).
            for (int g = 0; g < Groups; g++)
            {
                float sin = g == 0 ? 0f : angles[(i * angleCount + g - 1) * 2];
                float cos = g == 0 ? 1f : angles[(i * angleCount + g - 1) * 2 + 1];
                rotation.Clear();
                rotation[0] = 1f;
                rotation[4] = cos;
                rotation[5] = -sin;
                rotation[7] = sin;
                rotation[8] = cos;
                var frame = ResidueConstants.DefaultFrames.AsSpan((type * Groups + g) * 16, 16);
                for (int r = 0; r < 3; r++)
                {
                    for (int c = 0; c < 3; c++)
                    {
                        defaultR[3 * r + c] = frame[4 * r + c];
                    }

                    defaultT[r] = frame[4 * r + 3];
                }

                RigidMath.Compose(defaultR, defaultT, rotation, origin, local.Slice(g * 12, 9), local.Slice(g * 12 + 9, 3));
            }

            // chi2..chi4 frames chain onto chi1's (groups 4..7).
            for (int g = 5; g < Groups; g++)
            {
                RigidMath.Compose(local.Slice((g - 1) * 12, 9), local.Slice((g - 1) * 12 + 9, 3), local.Slice(g * 12, 9), local.Slice(g * 12 + 9, 3), tmpR, tmpT);
                tmpR.CopyTo(local.Slice(g * 12, 9));
                tmpT.CopyTo(local.Slice(g * 12 + 9, 3));
            }

            for (int g = 0; g < Groups; g++)
            {
                RigidMath.Compose(backboneR, backboneT, local.Slice(g * 12, 9), local.Slice(g * 12 + 9, 3), global.Slice(g * 12, 9), global.Slice(g * 12 + 9, 3));
            }

            for (int a = 0; a < Atoms14; a++)
            {
                int at = type * Atoms14 + a;
                if (ResidueConstants.Atom14Mask[at] == 0f)
                {
                    continue;
                }

                int g = ResidueConstants.Atom14ToRigidGroup[at];
                RigidMath.Apply(global.Slice(g * 12, 9), global.Slice(g * 12 + 9, 3), ResidueConstants.Atom14RigidGroupPositions.AsSpan(at * 3, 3),
                    atoms.AsSpan((i * Atoms14 + a) * 3, 3));
            }
        }

        return atoms;
    }
}
