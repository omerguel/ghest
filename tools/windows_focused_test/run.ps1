# Native regression checks for the focused Develop controls. No build is run.
# Run with Windows PowerShell. PNG files, CLI input, logs and results stay in Out.
# Example: .\tools\windows_focused_test\run.ps1 -Exe .\build\windows\Ghest\Ghest.exe `
#   -Photo 'D:\ghest-tools\redesign-photos\Alpine lake.jpg' -Out .\build\test-windows\focused-controls
[CmdletBinding()]
param(
    [string]$Exe,
    [Parameter(Mandatory = $true)]
    [string]$Photo,
    [string]$Out
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$utf8 = New-Object System.Text.UTF8Encoding($false)
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (!$Exe) { $Exe = Join-Path $scriptDir '..\..\build\windows\Ghest\Ghest.exe' }
if (!$Out) { $Out = Join-Path $scriptDir '..\..\build\test-windows\focused-controls' }
$Exe = [System.IO.Path]::GetFullPath((Resolve-Path -LiteralPath $Exe).ProviderPath)
$Photo = [System.IO.Path]::GetFullPath((Resolve-Path -LiteralPath $Photo).ProviderPath)
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = [System.IO.Path]::GetFullPath((Resolve-Path -LiteralPath $Out).ProviderPath)
# A lock limits this suite to one CLI app at a time. It does not touch other apps.
$lock = [System.IO.File]::Open((Join-Path $Out 'run.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $run = Join-Path $Out ('run-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
    New-Item -ItemType Directory -Path $run | Out-Null
    # Use a private bundle so that a parent task can replace the release build.
    $appDir = Join-Path $Out 'app'
    $copiedExe = Join-Path $appDir ([System.IO.Path]::GetFileName($Exe))
    if (![string]::Equals($Exe, $copiedExe, [System.StringComparison]::OrdinalIgnoreCase)) {
        New-Item -ItemType Directory -Force -Path $appDir | Out-Null
        Copy-Item -Path (Join-Path (Split-Path $Exe -Parent) '*') -Destination $appDir -Recurse -Force
    }
    $Exe = (Resolve-Path -LiteralPath $copiedExe).ProviderPath
    $exeHash = (Get-FileHash -LiteralPath $Exe -Algorithm SHA256).Hash
    Write-Host "bundle ready: $Exe"
    Write-Host "exe sha256: $exeHash"

    $commands = New-Object 'System.Collections.Generic.List[string]'
    $checks = New-Object 'System.Collections.Generic.List[object]'
    function Add-Input([string[]]$Lines) { foreach ($line in $Lines) { $commands.Add($line) } }
    function Shot([string]$Name) {
        # Relative shot paths also work when Out has spaces. The CLI does not quote paths.
        Add-Input @('move 400 60', 'frames 12', 'wait 30', "shot $Name.png")
    }
    function Check([string]$Name, [string]$Actual, [string]$Expected,
                   [string]$Region = 'photo', [bool]$Equal = $true) {
        $checks.Add([pscustomobject]@{name=$Name; actual=$Actual; expected=$Expected; region=$Region; equal=$Equal})
    }
    $tabs = @(
        [pscustomobject]@{name='edit'; x=680; mask=1; row=392; field='exposure'; value='1.25'; thumb=821},
        [pscustomobject]@{name='color'; x=839; mask=2; row=277; field='vibrance'; value='47'; thumb=835},
        [pscustomobject]@{name='detail'; x=919; mask=4; row=277; field='texture'; value='44'; thumb=833}
    )
    function Select-Tab($Tab) { Add-Input @("click $($Tab.x) 213", 'frames 8') }
    function Set-Values([int]$Mask, [bool]$PresenceOnly = $false) {
        Add-Input @('reset', 'frames 4')
        if ($Mask -band 1) {
            Add-Input @('sweep exposure 0.75 0.75 1')
            if (!$PresenceOnly) {
                Add-Input @('sweep temperature 8 8 1', 'sweep tint -5 -5 1',
                    'sweep contrast 12 12 1', 'sweep highlights -14 -14 1',
                    'sweep shadows 9 9 1', 'sweep whites 6 6 1', 'sweep blacks -7 -7 1')
            }
        }
        if ($Mask -band 2) {
            Add-Input @('sweep vibrance 35 35 1', 'sweep saturation 18 18 1')
            if (!$PresenceOnly) {
                Add-Input @('sweep hsl.Blue.hue 15 15 1', 'sweep hsl.Blue.saturation 12 12 1',
                    'sweep hsl.Blue.luminance 5 5 1')
            }
        }
        if ($Mask -band 4) {
            Add-Input @('sweep texture 30 30 1', 'sweep clarity 22 22 1', 'sweep dehaze 15 15 1')
            if (!$PresenceOnly) {
                Add-Input @('sweep sharpen_amount 55 55 1', 'sweep sharpen_radius 1.5 1.5 1',
                    'sweep sharpen_detail 45 45 1', 'sweep sharpen_masking 10 10 1',
                    'sweep nr_luminance 20 20 1', 'sweep nr_color 18 18 1')
            }
        }
        Add-Input @('wait 30')
    }

    Add-Input @('wait 30', 'reset', 'wait 30')
    # Independent reference images for all combinations of Basic, Color and Detail.
    foreach ($mask in 0..7) { Set-Values $mask; Shot "ref-$mask" }
    foreach ($mask in @(3,5,6)) {
        Check "reference group $mask changes the image" 'ref-7' "ref-$mask" 'photo' $false
    }
    Check 'reference image contains edits' 'ref-7' 'ref-0' 'photo' $false

    # Paste starts disabled. Check it on each task tab before the first Copy.
    Set-Values 0
    foreach ($tab in $tabs) {
        Select-Tab $tab
        Shot "$($tab.name)-empty"
        Add-Input @('click 760 559')
        Shot "$($tab.name)-disabled-paste"
        Check "$($tab.name): disabled Paste leaves the photo unchanged" "$($tab.name)-disabled-paste" 'ref-0'
        Check "$($tab.name): disabled Paste leaves the action bar unchanged" "$($tab.name)-disabled-paste" "$($tab.name)-empty" 'actions'
        Check "$($tab.name): tab change keeps the photo in place" "$($tab.name)-empty" 'ref-0'
    }
    Check 'Edit and Color show different controls' 'edit-empty' 'color-empty' 'inspector' $false
    Check 'Color and Detail show different controls' 'color-empty' 'detail-empty' 'inspector' $false
    Check 'Edit and Detail show different controls' 'edit-empty' 'detail-empty' 'inspector' $false
    Check 'Color tab selection changes' 'edit-empty' 'color-empty' 'tabs' $false
    Check 'Detail tab selection changes' 'color-empty' 'detail-empty' 'tabs' $false

    foreach ($tab in $tabs) {
        $name = $tab.name
        $without = 7 -bxor $tab.mask
        Set-Values 7
        Select-Tab $tab
        Shot "$name-modified"
        Check "${name}: all edits survive the tab change" "$name-modified" 'ref-7'
        # Native section eye: disable only this section, then restore its values.
        Add-Input @('click 936 246')
        Shot "$name-eye-off"
        Check "${name}: eye removes only this section" "$name-eye-off" "ref-$without"
        Select-Tab $tabs[(($tabs.IndexOf($tab)) + 1) % $tabs.Count]
        Shot "$name-eye-off-other-tab"
        Check "${name}: eye state survives a tab change" "$name-eye-off-other-tab" "ref-$without"
        Select-Tab $tab
        Add-Input @('click 936 246')
        Shot "$name-eye-on"
        Check "${name}: eye restores all values" "$name-eye-on" 'ref-7'
        # Native section reset; other tabs must retain their full parameter groups.
        Add-Input @('click 914 246')
        Shot "$name-section-reset"
        Check "${name}: section reset retains the other two sections" "$name-section-reset" "ref-$without"
        Add-Input @('key Z cmd')
        Shot "$name-section-undo"
        Check "${name}: section reset has one undo step" "$name-section-undo" 'ref-7'
        Add-Input @('key Z cmd shift')
        Shot "$name-section-redo"
        Check "${name}: section reset can be redone" "$name-section-redo" "ref-$without"
    }

    # Presence-only changes must make the Color and Detail header resets appear.
    Set-Values 7 $true
    Shot 'presence-all'
    foreach ($tab in @($tabs[1], $tabs[2])) {
        $name = $tab.name
        Set-Values (7 -bxor $tab.mask) $true
        Shot "presence-without-$name"
        Set-Values 7 $true
        Select-Tab $tab
        Shot "presence-$name-modified"
        Add-Input @('click 914 246')
        Shot "presence-$name-reset"
        Check "${name}: Presence-only changes enable header reset" "presence-$name-reset" "presence-without-$name"
        Check "${name}: Presence-only reset icon is visible" "presence-$name-modified" "presence-$name-reset" 'header-reset' $false
        Add-Input @('key Z cmd')
        Shot "presence-$name-undo"
        Check "${name}: Presence-only reset undo restores all three sections" "presence-$name-undo" 'presence-all'
    }

    foreach ($tab in $tabs) {
        $name = $tab.name
        Select-Tab $tab
        Set-Values 0
        Add-Input @("sweep $($tab.field) $($tab.value) $($tab.value) 1")
        Shot "numeric-$name-ref"
        Check "${name}: numeric reference changes the photo" "numeric-$name-ref" 'ref-0' 'photo' $false
        Set-Values 0
        Add-Input @("click 905 $($tab.row)", 'key A cmd', "type $($tab.value)", 'key Enter')
        Shot "numeric-$name-enter"
        Check "${name}: native numeric entry sets $($tab.field)" "numeric-$name-enter" "numeric-$name-ref"
        Add-Input @("dclick 678 $($tab.row)")
        Shot "numeric-$name-double-reset"
        Check "${name}: label double-click resets the value" "numeric-$name-double-reset" 'ref-0'
        Add-Input @('key Z cmd')
        Shot "numeric-$name-double-undo"
        Check "${name}: double-click reset has one undo step" "numeric-$name-double-undo" "numeric-$name-ref"
        Add-Input @("dclick $($tab.thumb) $($tab.row)")
        Shot "numeric-$name-thumb-reset"
        Check "${name}: thumb double-click resets the value" "numeric-$name-thumb-reset" 'ref-0'
        Add-Input @('key Z cmd')
        Shot "numeric-$name-thumb-undo"
        Check "${name}: thumb reset has one undo step" "numeric-$name-thumb-undo" "numeric-$name-ref"
        Add-Input @("click 937 $($tab.row)")
        Shot "numeric-$name-row-reset"
        Check "${name}: row reset icon resets the value" "numeric-$name-row-reset" 'ref-0'
        Add-Input @('key Z cmd')
        Shot "numeric-$name-row-undo"
        Check "${name}: row reset has one undo step" "numeric-$name-row-undo" "numeric-$name-ref"
    }

    # Copy a different combination from each tab. This detects a stale clipboard.
    foreach ($tab in $tabs) {
        $name = $tab.name
        $mask = switch ($name) { edit {7} color {3} detail {5} }
        Set-Values $mask
        Select-Tab $tab
        Shot "copy-$name-before"
        Add-Input @('click 680 559')
        Shot "copy-$name-modal"
        Check "${name}: bottom Copy opens its modal" "copy-$name-modal" "copy-$name-before" 'modal' $false
        Add-Input @('key Enter')
        Shot "copy-$name-done"
        Check "${name}: Copy closes without changing the photo" "copy-$name-done" "ref-$mask"
        Check "${name}: Copy enables bottom Paste" "copy-$name-done" "$name-empty" 'paste' $false
        Add-Input @('click 920 559')
        Shot "copy-$name-clear"
        Check "${name}: bottom Reset clears edits" "copy-$name-clear" 'ref-0'
        Add-Input @('click 760 559')
        Shot "copy-$name-paste"
        Check "${name}: bottom Paste restores the new clipboard" "copy-$name-paste" "ref-$mask"
    }

    # Each scroll container must retain its own offset. The bottom bar stays fixed.
    Set-Values 0
    Select-Tab $tabs[1]
    Shot 'scroll-color-top'
    Add-Input @('wheel 850 440 -3 3')
    Shot 'scroll-color-bottom'
    Check 'Color controls scroll' 'scroll-color-bottom' 'scroll-color-top' 'inspector' $false
    Select-Tab $tabs[2]
    Shot 'scroll-detail-top'
    Add-Input @('wheel 850 440 -2 3')
    Shot 'scroll-detail-bottom'
    Check 'Detail controls scroll' 'scroll-detail-bottom' 'scroll-detail-top' 'inspector' $false
    Select-Tab $tabs[0]
    Shot 'scroll-edit-return'
    Check 'Edit stays at its own scroll position' 'scroll-edit-return' 'edit-empty' 'inspector'
    Select-Tab $tabs[1]
    Shot 'scroll-color-return'
    Check 'Color keeps its scroll position' 'scroll-color-return' 'scroll-color-bottom' 'inspector'
    Check 'Color bottom actions stay fixed while scrolling' 'scroll-color-return' 'scroll-detail-top' 'actions'
    Select-Tab $tabs[2]
    Shot 'scroll-detail-return'
    Check 'Detail keeps its scroll position' 'scroll-detail-return' 'scroll-detail-bottom' 'inspector'
    Add-Input @('wheel 850 440 20 3')
    Shot 'scroll-detail-restored'
    Check 'Detail can return to the top' 'scroll-detail-restored' 'scroll-detail-top' 'inspector'
    Select-Tab $tabs[1]
    Add-Input @('wheel 850 440 20 3')
    Shot 'scroll-color-restored'
    Check 'Color can return to the top' 'scroll-color-restored' 'scroll-color-top' 'inspector'

    $inputPath = Join-Path $run 'input.txt'
    [System.IO.File]::WriteAllLines($inputPath, $commands, $utf8)
    # Quote native arguments for ProcessStartInfo on Windows PowerShell 5.1.
    function Quote-Argument([string]$Value) {
        '"' + [regex]::Replace([regex]::Replace($Value, '(\\*)"', '$1$1\"'), '(\\+)$', '$1$1') + '"'
    }
    $nativeArgs = @('--root', (Join-Path $run 'catalog'), '--module', 'develop',
        '--dpi', '1', '--size', '960x600', '--open', $Photo,
        '--script', $inputPath, '--screenshot', (Join-Path $run 'last.png'))
    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = $Exe
    $start.Arguments = ($nativeArgs | ForEach-Object { Quote-Argument $_ }) -join ' '
    $start.WorkingDirectory = $run
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $start
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    if (!$process.Start()) { throw 'The test app did not start.' }
    $stdout = $process.StandardOutput.ReadToEndAsync()
    $stderr = $process.StandardError.ReadToEndAsync()
    Write-Host "native CLI pid: $($process.Id); output: $run"
    # No global input and no process kill. Stop this suite if its app does not exit.
    if (!$process.WaitForExit(600000)) {
        throw "The test app did not exit in 600 seconds. PID $($process.Id). No process was killed."
    }
    $process.WaitForExit()
    $outText = $stdout.Result
    $errText = $stderr.Result
    [System.IO.File]::WriteAllText((Join-Path $run 'stdout.log'), $outText, $utf8)
    [System.IO.File]::WriteAllText((Join-Path $run 'stderr.log'), $errText, $utf8)
    $exitCode = $process.ExitCode
    $process.Dispose()
    if ($exitCode -ne 0) { throw "The native app failed ($exitCode). Read $run\stderr.log" }
    if (($outText + $errText) -match 'script line \d+:|bad argument:|cannot read script') {
        throw "The CLI reported an input error or a wait timeout. Read $run\stderr.log"
    }

    Add-Type -AssemblyName System.Drawing
    if (!(('FocusedPixels' -as [type]))) {
        Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @'
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Collections.Generic;
public static class FocusedPixels {
    public static string Hash(string path, int x, int y, int w, int h) {
        using (var source = new Bitmap(path)) {
            if (source.Width != 960 || source.Height != 600)
                throw new Exception("Expected a 960x600 native screenshot: " + path);
            using (var roi = source.Clone(new Rectangle(x,y,w,h), PixelFormat.Format32bppArgb)) {
                var data = roi.LockBits(new Rectangle(0,0,w,h), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
                byte[] bytes = new byte[w*h*4];
                try {
                    for (int row=0; row<h; row++)
                        Marshal.Copy(IntPtr.Add(data.Scan0,row*data.Stride),bytes,row*w*4,w*4);
                } finally { roi.UnlockBits(data); }
                using (var sha = SHA256.Create())
                    return BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
            }
        }
    }
    public static int SampleColors(string path) {
        using (var image = new Bitmap(path)) {
            var colors = new HashSet<int>();
            for (int y=100; y<500; y+=13)
                for (int x=20; x<620; x+=13) colors.Add(image.GetPixel(x,y).ToArgb());
            return colors.Count;
        }
    }
}
'@
    }
    $regions = @{
        photo = @(14,80,612,420)
        # Exclude the scroll bar fade at the right edge; retain all controls.
        inspector = @(650,232,296,306)
        actions = @(650,545,304,28)
        tabs = @(654,200,292,28)
        paste = @(730,550,65,18)
        'header-reset' = @(904,237,20,19)
        modal = @(350,95,260,340)
    }
    $hashes = @{}
    function Region-Hash([string]$Name, [string]$Region) {
        $key = "$Name/$Region"
        if (!$hashes.ContainsKey($key)) {
            $path = Join-Path $run "$Name.png"
            if (!(Test-Path -LiteralPath $path)) { throw "Missing screenshot: $path" }
            $r = $regions[$Region]
            $hashes[$key] = [FocusedPixels]::Hash($path, $r[0], $r[1], $r[2], $r[3])
        }
        $hashes[$key]
    }
    if ([FocusedPixels]::SampleColors((Join-Path $run 'ref-0.png')) -lt 128) {
        throw 'The photo region is blank or has too few colors. Check Photo and its viewport.'
    }
    $results = foreach ($check in $checks) {
        $actualHash = Region-Hash $check.actual $check.region
        $expectedHash = Region-Hash $check.expected $check.region
        $passed = (($actualHash -eq $expectedHash) -eq $check.equal)
        [pscustomobject]@{
            name=$check.name; passed=$passed; region=$check.region; expectEqual=$check.equal
            actual="$($check.actual).png"; expected="$($check.expected).png"
            actualHash=$actualHash; expectedHash=$expectedHash
        }
    }
    $timer.Stop()
    $failed = @($results | Where-Object { !$_.passed })
    $report = [pscustomobject]@{
        exe=$Exe; exeSha256=$exeHash; photo=$Photo; output=$run
        seconds=[math]::Round($timer.Elapsed.TotalSeconds,2)
        photoRoi=@{x=14;y=80;width=612;height=420}
        passed=(@($results).Count-$failed.Count); failed=$failed.Count; assertions=@($results)
    }
    [System.IO.File]::WriteAllText((Join-Path $run 'results.json'), ($report | ConvertTo-Json -Depth 8), $utf8)
    $results | Export-Csv -LiteralPath (Join-Path $run 'results.csv') -NoTypeInformation -Encoding UTF8
    foreach ($result in $results) {
        $state = if ($result.passed) { 'PASS' } else { 'FAIL' }
        Write-Host "$state $($result.name)"
    }
    Write-Host "$($report.passed) passed; $($report.failed) failed; $($report.seconds) seconds"
    Write-Host "results: $run\results.json"
    if ($failed.Count) { throw "$($failed.Count) focused control assertions failed. Read results.json and the PNG files." }
} finally {
    $lock.Dispose()
}
