# HLSL rules of the Direct3D 11 layer

`Gpu.D3d11` maps the binding indexes of Metal to registers. Compute shaders are `cs_5_0`,
vertex and pixel shaders `vs_5_0` and `ps_5_0`. One rule for all stages:

| Call                             | HLSL                                                  |
|----------------------------------|-------------------------------------------------------|
| `value` / `bytes` at i           | `cbuffer X : register(b<i>)`, i <= 12                 |
| `buffer` at i, read              | `ByteAddressBuffer x : register(t<i>)`, i <= 31       |
| `buffer` at i, write (compute)   | `RWByteAddressBuffer x : register(u<i>)`, i <= 31     |
| `texture` at i, read             | `Texture2D x : register(t<32+i>)`                     |
| `texture` at i, write (compute)  | `RWTexture2D<...> x : register(u<32+i>)`              |
| `sampler` at i                   | `SamplerState x : register(s<i>)`, i <= 7             |

- Buffers and bytes share one index space, as on Metal. Buffer offsets are multiples of 16.
- Always bound: `s8` linear clamp, `s9` point clamp, `s10` trilinear clamp, `s11` linear repeat.
- Compute: `cbuffer WM_Dispatch : register(b13) { uint3 wm_grid; uint wm_pad0; uint3 wm_groups; uint wm_pad1; }`
  holds the grid of `threads()`. Kernels check it: `if (any(id >= wm_grid)) return;`.
- Vertex: no vertex streams. Load from buffers with `SV_VertexID` and `uint idx : IDX`, which is
  `base + instance` of `draw_instances` (`SV_InstanceID` starts at 0 in Direct3D).
  `uint vtx : VTX` is `first + vertex`, for draws with a first vertex (`SV_VertexID` starts at 0).
- sRGB textures have a UNORM view for writes: the kernel encodes sRGB. RG11B10Float has no write view.
- A read of a writable texture works only for R32 formats: bind it a second time as read, or use two textures.
- No SIMD group functions; use `groupshared`.
