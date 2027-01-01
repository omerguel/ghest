# Agent taste memory

`tools/mcp/ghest_taste.py` stores local, opt-in grade preferences for the Ghest
agent. It learns from approved edits, corrections after AI edits, film choices
and tagged reference looks. It uses image statistics to grade a batch of photos
with those preferences.

The module uses the Python 3 standard library only. It has no network code.

## Opt-in and storage

Memory is off until the user calls `ghest_taste_opt_in` with
`{"enabled": true}`. While memory is off:

- `ghest_taste_record_*`, `ghest_taste_reference` add/remove and
  `ghest_taste_grade` fail with an error.
- `ghest_taste_status`, `ghest_taste_get`, reference list and forget still work
  as read or erase operations.
- No memory file is created.

The file is `<support>/agent-taste.json`. The support directory comes from the
`status` result (`support`). Writes go to a private temporary file in the same
directory (`0600` when supported), are flushed with `fsync`, and are moved into
place with `os.replace`. A failed write keeps the old file and removes the
temporary file. A corrupt file or an unknown version is reported and is not
overwritten.

Turning memory off keeps learned data. `ghest_taste_forget` deletes data.
Tags are stored in lowercase.

## Tools

| Tool | Purpose |
|------|---------|
| `ghest_taste_status` | Show `enabled`, `path`, `exists`, entry `counts` and `current_photo`. |
| `ghest_taste_opt_in` | `{enabled: bool}`. Turn memory on or off. |
| `ghest_taste_get` | Show counts and the learned `profile`. Optional `tags` limits entries to those with one of the tags. |
| `ghest_taste_record_approval` | Record an approved look. Optional `photo`, `patch`, `tags`, `name`. Without `patch`, read the current edit (or the `photo` edit). |
| `ghest_taste_record_correction` | Record an AI correction. Required `ai_patch`. Optional `photo`, `corrected_patch`, `tags`. Without `corrected_patch`, read the final edit of the current photo (or `photo`). |
| `ghest_taste_record_film` | Record a film preference. Optional `stock`, `enabled`, `settings`, `photo`, `tags`, `weight`. Without `stock`, read film from the photo edit. |
| `ghest_taste_reference` | `action`: `add`, `remove` or `list`. Add with `photo` and/or `patch`, `tags`, `note`, `weight`. Remove with `id` or `photo`. |
| `ghest_taste_forget` | Optional `what`: `all`, `approved`, `corrections`, `film`, `references`. Optional `tag` removes only entries with that tag. |
| `ghest_taste_grade` | Grade photos with learned taste. Dry run by default. |

### What is learned

Grade controls are stored as offsets from schema defaults. RAW temperature
uses the camera's as-shot white balance as the baseline (5500 K if unknown).
RAW and non-RAW temperature observations are kept separate. Learned controls are tone,
color, presence, HSL, color grading wheels, effects, detail and a set of film
numeric fields. Crop, masks, retouch spots, LUT ids and lens geometry are not
learned.

Inputs:

- Approved edit: weight 1. A full edit snapshot is a full observation. A sparse
  `patch` knows only the controls that it gives.
- Correction: weight 0.75. The final corrected look is an observation of the
  desired look. The difference `corrected - ai` is also stored as `bias` in the
  profile.
- Reference: weight from `weight` (default 1). A reference without `patch`
  reads the photo edit. A reference with `patch` is a sparse look.
- Film: stock votes use `weight` (default 1). `enabled: false` is a rejection
  vote. Film numeric settings are averaged per stock. Approved edits,
  corrections and references with film enabled also add film observations.
- Tags: a `tags` argument on `ghest_taste_get` or `ghest_taste_grade` limits
  observations to entries with at least one matching tag. Entries without a
  tag do not match a tag filter.

`profile.target_deltas` is the weighted average of learned offsets. Film stock
selection uses the highest positive vote score; ties go to the alphabetically
first stock. `settings_deltas` contains film field offsets for the selected
stock.

## Adaptive batch grading

`ghest_taste_grade` arguments:

- `photos`: optional ids or paths. Default: all catalog photos that are not
  missing.
- `tags`: optional memory tag filter.
- `apply`: default `false`. This is a dry run.
- `include_film`: default `true`.
- `max_size`: stats render long edge, `64..1024`, default `128`.
- `limit`: optional maximum number of photos.
- `name`: history step name, default `Taste grade`.

Each photo is handled in this order:

1. `get` the photo and read its `revision` and `edit`.
2. Select the photo if it is not current.
3. Call `render(photo=id, max_size=..., revision=revision)`. The photo is
   current and the revision matches the inspected state.
4. Compute image statistics from the sRGB RGB8 pixels: mean and median luma,
   p10 and p90 span, standard deviation, mean saturation, highlight and shadow
   clipping, warmth and magenta cast.
5. Build the proposed patch from the learned profile and the statistics. Only
   controls that differ from the current edit are included. Values are clamped
   to the schema ranges of that photo.
6. If `apply` is false, return `proposed` or `unchanged`. No `set` call occurs.
7. If `apply` is true and the patch is not empty, call
   `set(photo=id, name=name, revision=revision, patch=patch)` with the same
   revision string from `get`.

Statistics adjust learned offsets:

- Exposure moves toward a median luma of 0.45, gains less when highlights clip
  or shadows clip, and stays in `-3..3` stops.
- Contrast rises for flat images and drops for high-span images.
- Highlights and whites go lower when highlights clip; shadows and blacks rise
  when shadows clip.
- Temperature applies less when the photo is already warm in that direction.
  Tint applies less when the magenta cast is already in that direction.
- Vibrance and saturation apply less on saturated photos and a little more on
  muted photos.
- Negative vignette applies less on dark photos; positive vignette applies less
  on bright photos.

### Safety

- Dry run is the default. `set` is never called when `apply` is false.
- Revision guard: `get` supplies the revision. The same revision goes to
  `render` and `set`. A stale revision on `render` ends with `conflict` for that
  photo. A rejection from `set` ends with `conflict` or `error`. There is no
  automatic retry.
- No-op guard: an empty patch returns `unchanged` and does not call `set`. A
  `set` result with `changed: false` is also `unchanged`.
- Wrong photo guard: a `set` result for another photo is an error.
- Selection restore: the photo that was current before the batch is selected
  again in a `finally` block, including after errors. If restore fails, the tool
  raises an error. `selection_restored` reports the result. If no photo was
  current before the batch, there is no selection to restore.
- Memory file writes never occur during grading.

Per-photo status values: `proposed`, `applied`, `unchanged`, `conflict`,
`error`, `skipped`.

## Module API for the MCP server

`ghest_taste.py` provides:

```python
TOOLS  # list of MCP tool definitions: name, description, inputSchema
handle(name, args, call, render)  # returns a result dict; raises ValueError
```

The caller supplies:

- `call(method, params) -> dict`: native Ghest result, unwrapped. Raises
  `ValueError` on failure. It must handle pending `select` itself. This module
  uses `status`, `schema`, `get`, `photos`, `select` and `set` only. It does
  not call `preview`.
- `render(**kwargs) -> (width, height, bytes)`: tightly packed sRGB RGB8 bytes.
  Supports `max_size`, `photo` (must be current), `revision`, `before`, `patch`
  and `region`. This module calls it with `photo`, `max_size` and `revision`.
- `set` accepts optional `photo`, `name` and `revision` from `get`, plus
  `patch`.

Dispatch `ghest_taste_*` names to `handle` and merge `TOOLS` into the server
tool list. Convert `ValueError` into an MCP error result.

## Tests

The tests use a synthetic mock Ghest and synthetic pixels. They do not open the
app, read user photos or edit real sidecars.

```sh
python3 tools/mcp/test_taste.py
```
