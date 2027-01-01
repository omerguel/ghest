# Shaders of develop and film on Windows

The host code is the same on both systems. The HLSL files are ports of the Metal
files: the same math, the same sums in the same order, half precision where Metal
stores half. The rules for bindings are in [HLSL.md](../mtl/HLSL.md).
A change of a Metal kernel needs the same change in its port.

Differences, all marked "Windows" in the source:

- Ingest: each band of source rows goes to its own private buffer; the shader reads
  `src_row0`.
- A source texture that Direct3D refuses (resource size limit) is tried again smaller.
- Resample uses exact bilinear taps in float: the sampler has 8-bit weights and
  leaked 1/256 of the neighbor pixel (up to 9/255 at hard edges).
- Stores into half textures round to nearest in the shader before the store.
- Clipping overlay: in the develop pass (flag `Clip`), because `cs_5_0` cannot read
  the RGBA16F output in the histogram kernel.
- `coef_fit`: one group of 32 threads per texel with groupshared sums (no
  `simd_sum`); the prior logits are half-rounded floats.
- `dir_warp` keeps C(L) in a second half of its buffer; `dir_invert` reads it there
  instead of the curves texture that it writes.
- Kernels that read the texture they write get a copy.
- Texture clear: the kernel `wm_clear` instead of a render pass.
- Film Amount: the film render goes to its own texture, so `film_mix` can read it.
- Creative LUT: a `ByteAddressBuffer` in GPU memory. A table that the device refuses
  renders as a missing LUT. `cube_oetf` is an `if` chain, fxc flattens `switch` poorly.
- RAW: no GPU demosaic.

Not checked: a comparison of pixels with macOS on a real Windows GPU, and the speed
of the LUT buffer.
