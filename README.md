<p align="center"><img src="assets/icon.png" width="128" height="128" alt=""></p>

<h1 align="center">Ghest</h1>

<p align="center">
A photo editor for macOS with film looks, nodes and masks. Written in <a href="https://github.com/anomalyco/blood">Blood</a><br>
<a href="https://github.com/omerguel/ghest/releases/latest"><b>Download</b></a> ·
<a href="#build">Build</a> ·
<a href="#agents">Agents</a> ·
<a href="ARCHITECTURE.md">Architecture</a>
</p>

<p align="center"><img src="docs/media/hero.gif" alt="A photo gets a film look and a small grade. At the end a slider shows before and after."></p>

The edit runs on the GPU, so the photo follows each slider at once. Edits are saved in small files
beside your photos. The photos themselves do not change.

Ghest needs macOS 27 or later and a Mac with Apple silicon.

## Film

Ghest calculates what real film does: the light on the negative, the development and the print. There
are 27 films, and 8 papers and print films. Move the mouse over a name in the list, and the photo
shows that film. Grain, halation, push, printer lights and the rest of the darkroom have their own
controls.

## Masks

![The background of a leopard is selected and made darker, then the leopard gets more contrast.](docs/media/masks.gif)

One click selects the sky, the subject, the background or people. A box selects any object. Add
brushes, gradients, and ranges of color or brightness, and combine them. The models run on your Mac.

## Nodes

![A second node gets its own color wheels, then a parallel node makes the photo warmer.](docs/media/nodes.gif)

Build a grade from nodes in series, in parallel or in layers. Each node has its own controls, its own
picture and an amount.

## Detail

![A click on a tent shows it at full size in the panel. The panel gets wider, and sharpening shows at once.](docs/media/detail.gif)

The room below the controls shows the photo at 1:1. Click on the photo to choose the place. Hold the
mouse on the view to see it without the edit. Move and resize the panels as you like, and save the
layout.

## Library

![Fifty photos in the library, with folders, ratings and keywords.](docs/media/library.jpg)

Ghest works with the folders that you have. Sort your photos with collections, ratings, flags, color
labels, keywords and stacks.

## More

- Raw files from most cameras (DNG, ARW, CR2, CR3, NEF, RAF, RW2, ORF), JPEG, HEIC, TIFF, PNG and WebP
- Curves, hue curves, color mixer, point color, calibration, and LUTs from `.cube` files
- Histogram, waveform, parade and vectorscope
- Retouch: remove, heal, clone and red eye
- Lens profiles, perspective, and lens blur from a depth map
- HDR and panorama merge, and 2x super resolution
- Export to JPEG, PNG and TIFF in sRGB, Display P3, Adobe RGB or ProPhoto
- An undo history that is still there after a restart

## Keys

| Key | | Key | |
|---|---|---|---|
| `G` `D` | Library, Develop | `\` `Y` | Before, compare |
| `R` | Crop | `Z` | Zoom to 1:1 |
| `Shift` `W` | Masks | `J` | Show clipping |
| `K` | Brush | `1` to `5` | Rating |
| `M` | Linear gradient | `P` `X` `U` | Pick, reject, no flag |
| `Q` | Retouch | `Cmd` `C` `V` | Copy and paste the edit |
| `W` | White balance picker | `Cmd` `E` | Export |
| `Alt` `S` | New node | `Tab` `F` | Hide the panels, photo only |

## Agents

An AI agent can edit in the open app. You see each change, and you can undo it.

```sh
claude mcp add ghest -- /Applications/Ghest.app/Contents/Resources/mcp/ghest-mcp
```

The same controls are in a command line tool:

```sh
/Applications/Ghest.app/Contents/MacOS/ghest-cli set exposure=0.4 film.enabled=true
```

See [Agent control](docs/agent-control.md).

## Build

You need Xcode with the Metal toolchain, and [Homebrew](https://brew.sh).

```sh
brew install libraw jpeg-turbo sdl3 onnxruntime
./build.sh run        # build and start
./build.sh install    # put Ghest in /Applications
./build.sh test       # run all tests
```

The script also installs [Blood](https://github.com/anomalyco/blood), the language that Ghest is
written in. [ARCHITECTURE.md](ARCHITECTURE.md) explains the code. There is code for
[Windows](docs/windows.md) too, but nobody tests it at the moment.

## License

The code is [MIT](LICENSE). Film data is CC BY-SA 4.0 and lens profiles are CC BY-SA 3.0.
The raw shader [raw.metal](src/develop/shaders/raw.metal) is CDDL 1.0. See [NOTICE](NOTICE) for all terms.

## Credits

- Film data: made from [spektrafilm](https://github.com/andreavolpato/spektrafilm) by Andrea Volpato
  (CC BY-SA 4.0) and public datasheets, see [NOTICE](data/film/NOTICE)
- Lens profiles: [lensfun](https://github.com/lensfun/lensfun) (CC BY-SA 3.0)
- Libraries: LibRaw, libjpeg-turbo, SDL and ONNX Runtime
- Models: U²-Net, MODNet, MobileSAM, skyseg, Depth Anything V2, LaMa, Real-ESRGAN, YuNet and SFace,
  with links and licenses in [ai_models.json](data/ai_models.json)
- Photos on this page: [Unsplash](https://unsplash.com/license), see the
  [list of photographers](docs/media/README.md)

Kodak, Fujifilm, Ilford and CineStill are trademarks of their owners. Ghest has no connection to them.

Created in [T3 Code](https://t3.codes).
