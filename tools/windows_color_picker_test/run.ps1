param(
    [Parameter(Mandatory = $true)][string]$Exe,
    [string]$Out = (Join-Path $PSScriptRoot '../../build/color-picker-check')
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Add-Type -AssemblyName System.Drawing
$Exe = (Resolve-Path $Exe).Path
$Out = [IO.Path]::GetFullPath($Out)
New-Item -ItemType Directory -Force $Out | Out-Null
$lock = [IO.File]::Open((Join-Path $Out 'run.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    # Private bundle: this check never replaces or closes another app instance.
    $bundle = Join-Path $Out ('app-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force $bundle | Out-Null
    Copy-Item $Exe (Join-Path $bundle 'Ghest.exe')
    Copy-Item (Join-Path (Split-Path $Exe) '*.dll') $bundle
    Copy-Item (Join-Path (Split-Path $Exe) 'assets') $bundle -Recurse
    $photo = Join-Path $Out 'sample.png'
    $bitmap = New-Object Drawing.Bitmap 320, 240
    $graphics = [Drawing.Graphics]::FromImage($bitmap)
    $graphics.Clear([Drawing.Color]::FromArgb(64, 128, 192))
    $bitmap.Save($photo, [Drawing.Imaging.ImageFormat]::Png)
    $graphics.Dispose()
    $bitmap.Dispose()
    $results = New-Object 'System.Collections.Generic.List[object]'
    function Run-Case([string]$Name, [string]$Steps, [string]$Expected = '', [string]$Module = 'develop', [int]$Dpi = 2) {
        $scriptPath = Join-Path $Out "$Name.txt"
        $shot = Join-Path $Out "$Name.png"
        "wait 20`n$Steps`nframes 12`nshot $($shot.Replace('\','/'))" | Set-Content -Encoding ASCII $scriptPath
        # Separate catalogs prevent a previous exposure or crop from leaking in.
        $root = Join-Path $Out "catalog-$Name"
        $launchArgs = @('--root', "`"$root`"", '--open', "`"$photo`"", '--module', $Module,
                  '--size', '960x600', '--dpi', $Dpi, '--script', "`"$scriptPath`"")
        Set-Clipboard -Value 'not copied'
        $process = Start-Process -FilePath (Join-Path $bundle 'Ghest.exe') -WorkingDirectory $bundle -ArgumentList $launchArgs -Wait -PassThru -RedirectStandardOutput (Join-Path $Out "$Name.log") -RedirectStandardError (Join-Path $Out "$Name.err.log")
        if ($process.ExitCode) { throw "$Name exited with $($process.ExitCode)" }
        $value = [string](Get-Clipboard)
        $ok = !$Expected -or $value -ceq $Expected
        $results.Add([pscustomobject]@{name=$Name; passed=$ok; clipboard=$value; expected=$Expected})
        Write-Host "${Name}: $value"
        if (!$ok) { throw "$Name expected '$Expected', got '$value'" }
        return $value
    }
    # Overlay at 960x600 in Develop: Source (55,411), format (250,411).
    # The image is uniform, so a correct source value is independent of fit size.
    $start = "key I`nmove 300 250`nframes 12`nclick 55 411`nframes 3"
    $formats = @(
        @{name='hex'; expected=''},
        @{name='rgb'; expected=''},
        @{name='rgb-float'; expected=''},
        @{name='linear'; expected=''},
        @{name='hsv'; expected=''},
        @{name='css-rgb'; expected=''},
        @{name='css-hsl'; expected=''}
    )
    for ($i=0; $i -lt $formats.Count; $i++) {
        $wheel = if ($i) { "wheel 300 250 $i 1`nframes 12" } else { '' }
        $case = $formats[$i]
        $case.expected = Run-Case $case.name "$start`n$wheel`nclick 300 250`nframes 12"
    }
    # Decode and half-float conversion can change an 8-bit channel by one.
    # The tests of src/colorinspect check the exact formatting.
    $hex = $formats[0].expected
    if ($hex -notmatch '^#[0-9a-f]{6}$') { throw 'Invalid hex output' }
    foreach ($channel in @(0,1,2)) {
        $actual = [Convert]::ToInt32($hex.Substring(1 + 2 * $channel, 2),16)
        if ([Math]::Abs($actual - @(64,128,192)[$channel]) -gt 1) { throw 'Wrong source color' }
    }
    $shapes = @('^#[0-9a-f]{6}$', '^\d+, \d+, \d+$', '^-?\d+\.\d{4}, -?\d+\.\d{4}, -?\d+\.\d{4}$', '^-?\d+\.\d{4}, -?\d+\.\d{4}, -?\d+\.\d{4}$', '^\d+\.\d.?, \d+\.\d%, \d+\.\d%$', '^rgb\(\d+, \d+, \d+\)$', '^hsl\(\d+\.\d, \d+\.\d%, \d+\.\d%\)$')
    $numericTargets = @(@(), @(64,128,192), @(0.2510,0.5020,0.7529), @(0.0513,0.2159,0.5271), @(210,66.7,75.3), @(64,128,192), @(210,50.4,50.2))
    $tolerances = @(0,1,0.005,0.005,0.5,1,0.5)
    for ($i=1; $i -lt $formats.Count; $i++) {
        $value = $formats[$i].expected
        if ($value -notmatch $shapes[$i]) { throw "Wrong format: $value" }
        $numbers = [regex]::Matches($value, '-?\d+(\.\d+)?')
        for ($channel=0; $channel -lt 3; $channel++) {
            $actual = [double]::Parse($numbers[$channel].Value, [Globalization.CultureInfo]::InvariantCulture)
            if ([Math]::Abs($actual - $numericTargets[$i][$channel]) -gt $tolerances[$i]) { throw "Wrong conversion: $value" }
        }
    }
    Run-Case 'overlay-copy' "$start`nclick 150 440" $hex | Out-Null
    Run-Case 'source-after-edit' "sweep exposure 1 1 1`n$start`nclick 300 250" $hex | Out-Null
    $before = Run-Case 'edited' "key I`nmove 300 250`nframes 12`nclick 300 250"
    $after = Run-Case 'edited-exposure' "sweep exposure 1 1 1`nkey I`nmove 300 250`nframes 12`nclick 300 250"
    if ($before -eq $after -or $before -notmatch '#[0-9a-f]{6}' -or $after -notmatch '#[0-9a-f]{6}') { throw 'Edited values did not change with exposure' }
    Run-Case 'dpi1' "$start`nclick 300 250" $hex -Dpi 1 | Out-Null
    Run-Case 'wheel-wrap' "$start`nwheel 300 250 -1 1`nframes 12`nclick 300 250" $formats[6].expected | Out-Null
    Run-Case 'escape' "key I`nmove 300 250`nframes 12`nkey Escape`nclick 300 250" 'not copied' | Out-Null
    # Loupe uses Library plus E. Its overlay is 32 points higher than Develop.
    Run-Case 'loupe' "key E`nwait 20`nkey I`nmove 450 240`nframes 12`nclick 279 379`nframes 4`nclick 450 240" $hex -Module library | Out-Null
    # Hold Alt without the toggle; release only after the copy finishes.
    Run-Case 'alt-hold' "move 300 250`nkeydown A alt`nframes 12`nclick 55 411 alt`nframes 4`nclick 300 250 alt`nframes 12`nkeyup A" $hex | Out-Null
    Run-Case 'white-balance' "key I`nmove 300 250`nframes 12`nkey W`nframes 4`nclick 300 250" 'not copied' | Out-Null
    Run-Case 'compare-before' "sweep exposure 1 1 1`nkey Y`nkey I`nmove 160 240`nframes 12`nclick 160 240" $before | Out-Null
    Run-Case 'compare-after' "sweep exposure 1 1 1`nkey Y`nkey I`nmove 480 240`nframes 12`nclick 480 240" $after | Out-Null
    # A large quadrant chart makes wrong coordinates visible. 2:1 exceeds
    # fit on both display scales, so a pan crosses the source center line.
    $photo = Join-Path $Out 'quadrants.png'
    $bitmap = New-Object Drawing.Bitmap 1280, 480
    $graphics = [Drawing.Graphics]::FromImage($bitmap)
    $graphics.FillRectangle([Drawing.Brushes]::Red, 0, 0, 640, 240)
    $graphics.FillRectangle([Drawing.Brushes]::Lime, 640, 0, 640, 240)
    $graphics.FillRectangle([Drawing.Brushes]::Blue, 0, 240, 640, 240)
    $graphics.FillRectangle([Drawing.Brushes]::White, 640, 240, 640, 240)
    $bitmap.Save($photo, [Drawing.Imaging.ImageFormat]::Png)
    $graphics.Dispose()
    $bitmap.Dispose()
    $red = Run-Case 'map-fit-red' "$start`nclick 180 175"
    $green = Run-Case 'map-fit-green' "$start`nclick 450 175"
    $blue = Run-Case 'map-fit-blue' "$start`nclick 180 350"
    if ($red -notmatch '^#f[ef]0[01]0[01]$' -or $green -notmatch '^#0[01]f[ef]0[01]$' -or $blue -notmatch '^#0[01]0[01]f[ef]$') { throw 'Fit mapping failed' }
    Run-Case 'map-rotate' "key Right_Bracket cmd`n$start`nclick 250 175" $blue | Out-Null
    Run-Case 'map-crop' "sweep crop.rect.x 0.5 0.5 1`nsweep crop.rect.w 0.5 0.5 1`nsweep crop.rect.h 0.5 0.5 1`n$start`nclick 300 250" $green | Out-Null
    Run-Case 'map-zoom-pan' "$start`nclick 612 56`nframes 12`nkeydown Space`ndrag 300 250 150 250 10`nkeyup Space`nframes 12`nclick 180 175" $green | Out-Null
    $results | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $Out 'results.json')
    Write-Output "Passed $($results.Count) color picker UI cases."
} finally {
    $lock.Dispose()
}
