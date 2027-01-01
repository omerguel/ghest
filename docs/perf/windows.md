# Windows performance

Measured on 2026-10-24 with the native Windows x64 release build and an
RTX 2080. The photo is a generated 6000 × 4000 JPEG chart. The view is
1440 × 900 points at 2× scale (2880 × 1800 pixels). Film is off in this
measurement. Other work ran on the host during the checks.

The existing app script runner sweeps exposure from −1 to +1 in 60
frames, clarity from −50 to +50 in 30 frames, and pans for 60 frames at
1:1. `mark` records the CPU and GPU time. Frame time is the larger of the
two. These are measurements after the photo has loaded.

| action | frame p50 | frame p95 | max |
| --- | ---: | ---: | ---: |
| exposure | 1.37 ms | 3.02 ms | 3.27 ms |
| clarity | 1.01 ms | 3.06 ms | 3.68 ms |
| pan | 1.07 ms | 2.76 ms | 2.87 ms |

None of these measured edit or pan frames exceeded 8 ms. In 120 idle
frames, all painter work was skipped. Idle CPU frame time was 0.13 ms at
p50 and 0.20 ms at p95. The exposure screenshots before and after the
settle wait have the same SHA-256 hash.

The painter test at 2400 × 1500 pixels passes all checks: cached and full
repaint pixels match, unchanged frames do no GPU work, clipping and
opacity groups work, and 300 stacked transparent shapes have the expected
color. A slider move repaints 15 of 14,100 tiles. Float32 accumulation
keeps the precision of the macOS painter; photo textures stay float16.
Full painter repaint measured about 2.1 ms GPU on this host.

The window probe presented at 120 Hz. After the initial frame credit was
consumed, the display wait took about 8 ms and input to display took about
8.4 ms over 119 frames.

Photo loading and first-use shader compilation can exceed 16 ms. Decode
checks measured about 51 ms for the 24 MP JPEG, 272 ms for the PNG, and
47 ms for a synthetic 1200 × 800 DNG. These values are specific to the
test files. They do not measure all camera formats or storage devices.

The port uses the shared app, develop and film host code. This host cannot
run the macOS build, so there is no pixel-by-pixel cross-platform comparison.
