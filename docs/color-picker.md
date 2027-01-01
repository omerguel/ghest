# Color picker

In Loupe or Develop, hold Alt/Option over the image. Press `I` or select
**Color** to keep the picker on. Press `I` again or Escape to turn it off.
Hold Space to pan while the toggle is on. White balance stays on `W` and its
own eyedropper button.

Select **Source** or **Edited**. Click the value or the image to copy the
value. Use the wheel over the image or overlay to change format. Click the
format label to change it without a wheel. The overlay stays in the lower
left corner so its controls can be reached without changing the sample.

Source reads one stored texel from the ingested image, before white balance,
the default raw look, tone, color, detail and film edits. Edited reads one
pixel from the finished image at the current view resolution, after these
stages. It includes the view's resampling. The clipping warning is hidden
while the picker is active so its red and blue marks do not change the
value. Crop guides and UI are never sampled.

The picker requests full resolution. While it loads, **Preview** identifies
values from the current preview. The source uses the pipeline's texture
resolution (at most 16384 pixels on its long edge).

All output uses sRGB primaries and D65 white. The source texture is linear
Rec.2020 and the edited texture is linear Display P3; both are converted to
linear sRGB before formatting.

| Format | Transfer and range |
| --- | --- |
| Hex | sRGB transfer, clipped to 0–1, nearest 8-bit values, `#rrggbb` |
| RGB | sRGB transfer, clipped to 0–1, nearest integers 0–255 |
| RGB float | sRGB transfer, clipped to 0–1, four decimal places |
| Linear RGB | Identity transfer, four decimal places; retains negative and HDR values |
| HSV | Derived from encoded, clipped sRGB; hue in degrees, S and V in percent |
| CSS rgb() | sRGB transfer, clipped to 0–1, nearest integers 0–255 |
| CSS hsl() | Derived from encoded, clipped sRGB; hue in degrees, S and L in percent |

The sRGB transfer is `12.92*x` at or below `0.0031308`, otherwise
`1.055*x^(1/2.4)-0.055`. HSV/HSL use hue zero for gray. Alpha is not copied.
The clipboard receives exactly the displayed value, without the format or
color space label. The swatch uses encoded, clipped sRGB for every format.

Coordinates use the same geometry as rendering: device pixel centers,
rounded view layout, crop, straighten, quarter turns, flip, EXIF orientation,
and zoom-cache texture offsets. Transparent image margins and film borders
are excluded from source sampling.

Sampling copies two RGBA16Float texels into a 512-byte shared buffer using
256-byte row alignment. Metal and Direct3D 11 use their existing blit paths.
The input thread polls command completion on later frames. It never calls
`waitUntilCompleted` or synchronous texture readback for the picker. One
request can be in flight; results carry a source/render/coordinate key.
Old results cannot replace the current value. An image click holds its
position until that sample is ready, then copies it.

`./build.sh test colorinspect` checks formats, transfer and out-of-gamut handling,
`./build.sh test develop` the coordinate mapping and the GPU copy path with a synthetic
image. They need no external photo.

For the app and clipboard checks on Windows, run:

```powershell
tools/windows_color_picker_test/run.ps1 -Exe build/windows/Ghest/Ghest.exe
```

The UI check creates its own test images, copies the app into a private
bundle, and uses separate catalogs. It checks all formats, source and edited
values, wheel wrap, Escape, white balance, Loupe, Alt hold, comparison,
HiDPI, crop, rotation and pan. It writes screenshots, logs and `results.json`.
