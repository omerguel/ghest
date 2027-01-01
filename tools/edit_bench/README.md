# Edit bench

Offscreen drag test of every edit control (develop sliders, film controls on
the print, scan, slide and B&W paths). Each control is swept over its range
in 60 frames at 120 Hz with the mouse held (script command `sweep`), then
100 frames run after the release (debounced save and thumbnail refresh).
The stage profiler (`src/app/gprof.blood`, `GHEST_PROF=1`) prints one `bench`
line per control: frame time (max of CPU and GPU) p50 / p95 / max, CPU,
GPU, frames over 8 ms, and the p95 CPU / GPU time of each stage.

    ./build.sh release && mkdir -p /tmp/a && cp -R build/ghest build/assets /tmp/a
    # ... change, build, copy to /tmp/b
    tools/edit_bench/ab.sh /tmp/a /tmp/b PHOTO.dng 3 dev film devfilm scan slide bw

Groups: dev (develop sliders, film off), film (film controls, default stock
and print), devfilm (develop sliders with film on), scan, slide, bw. The two
builds run in turn on the same load; the table shows the median over rounds.
Results: docs/perf/edit.md.
