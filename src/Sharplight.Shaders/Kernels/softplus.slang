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
