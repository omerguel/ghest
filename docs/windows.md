# Windows

macOS and Windows use the same source and the same build tool. The app needs
Windows 10 version 1903 or later, a GPU with Direct3D 11.1, and a CPU with AVX2.

## Build on Windows

Install Visual Studio 2022 Build Tools (Desktop development with C++) with the
Windows SDK, LLVM (`winget install LLVM.LLVM`), and 7-Zip.

```powershell
.\build.ps1 run-release
.\build.ps1 bundle
.\build.ps1 help
```

Each run updates Blood to the newest version. The first run downloads the
checked versions of SDL, FFmpeg, LibRaw, TurboJPEG, ONNX Runtime and the MSVC
runtime into `build/deps`. It builds LibRaw from source. Later builds use these
files. To change a version, change its row in `tools/build/deps.blood`.

The app is `build/windows/Ghest/Ghest.exe`. The portable package is
`build/Ghest-windows-x64.zip`. Extract the full package before you run it, and
keep the files beside the executable. The app does not need administrator access.

## Build on macOS

```sh
brew install llvm@22 lld@22 sevenzip
./build.sh bundle --windows
```

This makes the same package. The first run downloads the Windows SDK with xwin
(about 600 MB, needs cargo). `GHEST_XWIN` is the path of an SDK that is already
there.

## Differences from macOS

- `Ctrl` takes the place of `Cmd` in all shortcuts.
- The GPU layer uses Direct3D 11 (`src/mtl`). The HLSL shaders are in `assets`.
  The first run compiles them and saves a cache in `%LOCALAPPDATA%/ghest/shaders`.
  [HLSL rules](../src/mtl/HLSL.md) and [notes about the shaders](../src/develop/WINDOWS.md).
- The painter draws quads, not compute tiles.
- The window uses SDR sRGB. Photo processing and export keep their 16-bit and
  wide color paths.
- Full RAW decodes use the CPU path of LibRaw, not the GPU demosaic.
- The Performance window is not available.

## Checks

```powershell
.\build.ps1 test            # the tests of all packages
.\build\windows\Ghest\Ghest.exe --root C:/Temp/ghest-check --open C:/Photos/photo.jpg --module develop --script steps.txt --screenshot result.png --dpi 2
```

The second command runs the app without a window. Use a separate `--root` folder:
it has its own catalog, and the saved window position does not change. The script
commands are at the top of `src/app/script.blood`. Set `GHEST_PERF=1` and use the
commands `stats` or `mark` to record frame times.
