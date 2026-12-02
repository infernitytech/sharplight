#pragma once
// softplus(v) = log(1 + exp(v)) without the f32 cancellation of 1 + exp(v) for v << 0: Mamba-2 dt biases go down to -12
// (granite-4.0-h-tiny), where log(1 + exp(v)) in f32 is off by ~1 %. Below exp(v) = 0.1 a series of log1p (relative error
// < 2e-7), above it the plain form; v > 20 returns v (as the CPU kernel).
float ssm_softplus(float v)
{
    if (v > 20.0) return v;
    float e = exp(v);
    if (e >= 0.1) return log(1.0 + e);
    return e * (1.0 - e * (0.5 - e * (1.0 / 3.0 - e * (0.25 - e * (0.2 - e * (1.0 / 6.0))))));
}

// exp(x) - 1 for the scan's decay exp(dt' A) = 1 + ssm_expm1(dt' A), applied as fma(S, ssm_expm1(dt' A), S) (#783). The decay of
// small dt' lies within ~1e-5 of 1, where one ulp of exp(x) is ~1e-3 of the decay's distance from 1: the Apple GPUs' exp (Metal,
// MoltenVK) carried such an error consistently, and the state, which hardly decays then, summed it over thousands of rows (outputs 10-25x
// further from a float64 scan than the CPU's). Below |x| = 0.5 a Taylor series (relative error < 1e-8), above it the plain form.
float ssm_expm1(float x)
{
    if (abs(x) >= 0.5) return exp(x) - 1.0;
    return x * (1.0 + x * (1.0 / 2.0 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x * (1.0 / 120.0 + x * (1.0 / 720.0
        + x * (1.0 / 5040.0 + x * (1.0 / 40320.0 + x * (1.0 / 362880.0)))))))));
}
