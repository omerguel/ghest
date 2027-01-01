# Agent control

Ghest can be controlled by an AI agent through a local control server and
`ghest-cli`. The running app owns the edit state: every change an agent makes
appears in the Ghest UI at once, can be undone in the history, is saved to the
photo sidecar, and user changes made in the UI show up in the next `get`.
Agents use the same validated controls as the sliders, with the same ranges.

## Start Ghest

Open the photo (or folder) and leave Ghest running:

```sh
open -a Ghest --args --open /path/to/photo.dng
```

The app writes `<support>/control.json` (default `~/Library/Application Support/Ghest/control.json`).
A `--root DIR` run uses `DIR/support/control.json` instead.

## CLI (`ghest-cli`)

`./build.sh install` puts `ghest-cli` in `/Applications/Ghest.app/Contents/MacOS/ghest-cli`
and links `~/.local/bin/ghest-cli` to it.

```sh
ghest-cli status
ghest-cli photos
ghest-cli get
ghest-cli schema
ghest-cli preview /tmp/photo.jpg --max 1600 --quality 85
ghest-cli set exposure=0.65 temperature=5600 shadows=22 tint=-4
ghest-cli set '{"contrast": 18, "hsl": {"red": {"saturation": -20}}}'
ghest-cli set film.enabled=true film.stock='"kodak_portra_400"' film.grain=0.8
ghest-cli set 'curve_rgb=[[0,0],[0.25,0.2],[0.75,0.82],[1,1]]'
ghest-cli set crop='{"x":0.05,"y":0.05,"w":0.9,"h":0.9,"angle":0,"aspect":0}'
ghest-cli undo
ghest-cli redo
ghest-cli reset
ghest-cli select /path/to/photo.dng
```

`set` takes a partial JSON object with the same keys as the sidecar (run
`ghest-cli schema` for types, ranges, enums and defaults) or `KEY=VALUE` pairs
where dots nest objects (`film.grain=0.8`, `hsl.red.saturation=-20`,
`grade_shadows.hue=210`). Unknown keys, wrong types and out-of-range values are
rejected before anything changes.

Supported controls: white balance, tone, presence, curves, HSL, color grading,
calibration, point color, detail, effects, lens blur, crop/rotate/flip, lens
corrections, transform, film, LUT, masks, retouch spots, reset/undo/redo.

The CLI `preview` command writes a JPEG or PNG. It does not replace an
existing file that you name: use `raw preview` with `overwrite: true` for
that. The MCP `ghest_preview` tool returns a JPEG in memory and writes no
file. `ghest_export` writes a file.

The app answers a request when its work is done (a model run, a full-size
export). `--timeout SECONDS` (1..3600, default 60) sets the longest wait for
the answer. When there is no answer in that time, the request can still
complete.

Use `ghest-cli raw METHOD JSON` for native control methods. Use `-` instead
of JSON to read a request from stdin. Examples:

```sh
ghest-cli raw get '{"modified_only":true}'
ghest-cli raw validate '{"patches":[{"exposure":0.3},{"highlights":-15}]}'
ghest-cli raw render '{"region":[0.2,0.3,0.25,0.25],"max_size":800}'
```

`render` and `reference` return `width`, `height`, `format: "rgb8"` and
base64 `data` (packed sRGB). `render` with `format: "jpeg"` returns a JPEG in
`data` (`quality` 1..100, default 85). `reference` takes an absolute local
`path`.

A method that returns an edit takes `edit`: `full` (default), `changes` (only
the values that the call changed, in patch shape, in `changes`), `modified`
(the differences from the photo defaults) or `none`. A request waits up to 12
seconds for a photo that loads. Then it gives `photo is still loading; try
again`.

## MCP server

`tools/mcp/ghest_mcp.py` is a Python 3 stdio MCP server. On macOS,
`~/.local/bin/ghest-mcp` launches the copy in the installed app.
It exposes `ghest_status`, `ghest_photos`,
`ghest_schema`, `ghest_luts`, `ghest_models`, `ghest_preview`, `ghest_export`,
`ghest_get_edit`, `ghest_set_edit`, `ghest_reset_edit`, `ghest_undo`,
`ghest_redo`, `ghest_history`, `ghest_select_photo`, `ghest_open_path`,
`ghest_rate`, `ghest_raw` and the grading tools below. Only free-text
segmentation needs optional Python packages. The server sends its work order
as `instructions` at `initialize`. Each tool has a read-only or destructive
annotation.

- `ghest_status` also gives the metadata of the current photo and the open
  sessions.
- `ghest_photos` returns one page: `offset`, `limit` (default 50, maximum
  500), `filter` (text in the path), `edited`, `min_rating`, `flag`, `label`
  and `detail` (rating, flag, label and file metadata). The result has
  `total`, `offset`, `count` and `photos`.
- `ghest_rate` sets `rating` (0..5), `flag` (`none`, `pick`, `reject`) and
  `label` (`none`, `red`, `yellow`, `green`, `blue`, `purple`) of the current
  photo, of `photo`, or of 1..2000 `photos`.
- `ghest_export` writes the current edit of the current photo to `path` as a
  JPEG or PNG (sRGB, no metadata). Without `max_size` (64..16384) the file
  has full resolution. `overwrite: true` replaces an existing file.
- `ghest_models` lists the local AI models: `installed`, `bundled`, `bytes`,
  `use`, and `loaded: true` for a model in memory. `download: "ID"` starts
  the download of one model. Call the tool again for the progress
  (`downloading`, 0..1).

Claude Code:

```sh
claude mcp add ghest -- ~/.local/bin/ghest-mcp
```

opencode (`~/.config/opencode/opencode.json`):

```json
{
  "mcp": {
    "ghest": {
      "type": "local",
      "command": ["~/.local/bin/ghest-mcp"],
      "enabled": true
    }
  }
}
```

Set `GHEST_CLI` to use a different `ghest-cli`, or `GHEST_ROOT` to match a
Ghest started with `--root`.

## Grade a photo

1. Use `ghest_select_photo` to open a path or catalog ID in Develop.
2. Read `ghest_get_edit` and keep its `revision`. Set `modified_only: true`
   to see differences from this photo's defaults. `ghest_schema` accepts an
   optional `photo` and describes controls, ranges and stored coordinates.
3. Use `ghest_preview`, `ghest_analyze` and `ghest_sample` to check the grade.
   The preview waits for the full photo. `photo` and `revision` guard the
   current selection and edit. `region` is `[left,top,width,height]` in the
   cropped frame, normalized to 0..1. Regions use native resolution up to
   `max_size` (default 1024, 64..4096). The image is a JPEG (`quality`
   1..100, default 85); `format: "png"` gives exact pixels. `clipping: true`
   shows highlights in red and shadows in blue. `mask: 0` shows the first
   group overlay.
4. Pass `patch` or `patches` to `ghest_validate_edit` or `ghest_preview` to
   test the changes. `before: true` renders from defaults. Validation returns
   the proposed `changes`, the `revision` of the proposed edit, and the
   original `base_revision`.
5. To save, call `ghest_set_edit` with the original revision, an optional
   `name` and one `patch` or 1..64 ordered `patches`. Ghest validates the
   entire list and records a changed edit as one undo step. `preview: true`
   includes an inline image. A `preview_error` means the edit succeeded but
   the image failed. Check the current edit before retrying.

A tool that writes returns only the values it changed (`changes`), the new
`revision` and the history position (`cursor`, `can_undo`, `can_redo`,
`count` and the current `step`). Set `return_edit: true` for the full edit
and all step names. The error for an unknown control name lists the names
that are near it.

A revision identifies the photo and edit values. Undo back to the same values
restores the same revision. `ghest_undo`, `ghest_redo` and `ghest_reset_edit`
also accept a revision. On a conflict, read the edit again.

For histograms, palettes, waveform, vectorscope and matching an external still
without importing it, see [Image analysis](agent-analysis.md). For optional
preference storage and adaptive batches, see [Taste memory](agent-taste.md).
Memory is off by default. Batches default to a dry run. Writes are atomic
per photo; a conflict on one photo does not roll back earlier photos.

## Compare candidates

Each line below is an MCP tool name followed by its arguments. Substitute the
session ID returned by the first call.

```text
ghest_begin_session   {"name":"Evening light"}
ghest_try_edit        {"session":"ID","candidate":"A","patch":{"exposure":0.3}}
ghest_try_edit        {"session":"ID","candidate":"B","from":"A","patch":{"highlights":-25}}
ghest_compare         {"session":"ID","max_size":768}
ghest_commit_session  {"session":"ID","candidate":"B","preview":true}
```

Trials live in the MCP process. Only the commit changes the photo in Ghest.
`ghest_discard_session` takes `session` and drops all candidates. A change
of the original grade outside the session gives a revision conflict. Set
`rebase: true` on `ghest_try_edit`, `ghest_compare` or `ghest_commit_session`
to continue on the current edit. Each server can keep 16 sessions with up to
24 candidates each. `ghest_status` lists the open sessions. Without a
session, `ghest_compare` shows defaults and the current grade. Its default
`max_size` is 768. Supply `variants` for up to six images, e.g.
`[{"label":"Current"},{"label":"Brighter","patch":{"exposure":0.5}}]`.

## Masks

Mask creation changes the edit immediately. Use `revision` to protect the
photo. Group names can contain up to 23 UTF-8 bytes. The coordinates of the
mask tools are fractions of the final cropped frame, as in a preview.

```text
ghest_mask         {"kind":"sky","opts":{"expand":-2,"feather":10},"adjust":{"highlights":-25}}
ghest_mask         {"kind":"object","point":[0.45,0.6],"opts":{"group":0,"op":"subtract"}}
ghest_mask         {"kind":"linear","from":[0.5,0],"to":[0.5,0.4],"adjust":{"exposure":-0.5}}
ghest_region_mask  {"target":"depth","range":[0.4,0.9],"refine":true,"adjust":{"clarity":-12}}
ghest_list_masks   {}
ghest_edit_mask    {"id":"m3","patch":{"adjust":{"exposure":-0.2}}}
```

- Model kinds: `subject`, `background`, `people`, `sky`, `object`. Object
  prompts take a `point` or `box` in the same frame as the preview. `box`
  uses the `region` format. Shape kinds: `linear` (`from`, `to`), `radial`
  (`center`, `radius`, `angle`) and `luminance` (`range` 0..100). The model
  runs in the background of the request. A mask request downloads no model:
  a missing model is an error that names its ID. Use `ghest_models` or the
  Ghest Masks panel to install it.
- The result of a model or region mask gives `coverage` (percent of the
  photo) and `box`. A mask that selects nothing is an error and adds
  nothing, unless `allow_empty` is true. A request for a mask that the edit
  has already returns that mask with `existing: true` and adds no duplicate,
  unless `new` is true. `ghest_mask` takes `new` and `allow_empty` in `opts`.
- `ghest_region_mask` uses a relative depth interval, `skin` or `vegetation`.
  Skin is the person matte times the skin color of the faces in the photo:
  there is no skin mask without a person. Vegetation uses a color estimate.
  Inspect the overlay before applying strong adjustments. `invert`,
  `feather`, guided `refine`, `group` and `op` are optional.
  Ghest saves the selection as brush data in the photo sidecar. Native
  `region_mask` also accepts `target: "raster"`, `width`, `height` and
  base64 grayscale `data` in stored, unrotated coordinates. With
  `upright: true` the rows are those of the upright photo.
- For a text prompt such as `{"target":"car","exclude":["windows"]}`, the
  macOS launcher looks in `~/Library/Application Support/Ghest/` for the
  `clipseg-env` Python environment and `models/clipseg-rd64-refined/` model.
  With both installed, it runs offline. To use a custom setup, set
  `GHEST_CLIPSEG` to a directory with the processor, tokenizer, config and
  safetensors weights and put the matching `python3` on `PATH`. The environment
  needs PyTorch, Transformers, safetensors and Pillow. Restart the MCP server
  after installation. No model files are downloaded by the server.
  Up to five exclusion prompts are supported. Text prompts use the current
  photo and accept `opts.feather` and `opts.invert`. A prompt without a
  confident selection is an error. With no exclusions,
  built-in targets such as `sky` and `skin` use their native implementations.
- `ghest_list_masks` returns the ID of each mask: `m` and the uid of its
  first component. The ID stays the same while the mask has that component.
  The old `REVISION:INDEX` form is valid for the current revision only.
  `ghest_edit_mask` merges local `adjust` keys; `components` replaces
  the entire component list. Use `delete: true` to remove a group. Preserve
  brush and AI component IDs and object prompts when editing a group.
  Low-level `masks` and `spots` arrays use stored normalized coordinates;
  consult `ghest_schema` for the geometry of each kind. A spot needs `kind`,
  `center` and `radius`; `heal` and `clone` also need `source`. A spot
  without `feather`, `opacity`, `pupil` or `darken` gets the values of a new
  spot in the retouch tool (50, 100, 50, 50).
- `nodes` and `node_out` are the node graph of the edit; they are absent when the edit
  has one node. The request parameter `node` reads or patches the grade of one node.
- `bypass` turns parts of a grade off without a change of their values: a list of
  `detail`, `basic`, `lut`, `curve`, `color`, `wheels`, `effects`. Film has its
  own `film.enabled`. A mask with `whole: true` and no components is a node that
  acts on the whole image; components added later limit it.

## Tests

```sh
python3 -B -m unittest discover -s tools/mcp
./build.sh test catalog
./build.sh test app
./build.sh
python3 -B tools/mcp/smoke.py
```

The smoke test uses a temporary catalog and synthetic photos. Set
`GHEST_TEST_SKY` to a local `skyseg.onnx` file to include sky inference.
