Raw results of docs/benchmarks.md section 127 (issue #94, RTX PRO 6000 Blackwell).

* `micro.txt`: kernel A/B, `SHARPLIGHT_SKINNY_CFG=1,8,64` vs `1,16,64`, Vulkan.
* `steps.txt`, `steps_confirm.txt`: BatchBench steps. `base` = 8 subgroups everywhere, `old` = the section 125 rule. In
  `steps_confirm.txt`, `new` is an intermediate rule (no 16 subgroups at all from 160 compute units), which runs the same
  kernels as `base` on this card, so its spread against `base` is the noise. Summary: `python3 summ.py <file>`.
* `probe.txt`: which matrices take 16 subgroups (`none`, `all`, `dual`, `single`). `dual` is the final rule for Q8_0 and
  `none` for FP8. Summary: `python3 summ_probe.py probe.txt`.
