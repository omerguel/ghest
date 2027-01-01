# Starts the Ghest GUI on a separate catalog and checks the native window:
# first bounds against the monitor work area, resize redraw, maximize and
# restore, the hit test and hover of the custom title row buttons, F11 full screen, idle CPU, and the
# close paths (system close, Alt+F4). All input goes as window
# messages to the test window only; no global mouse or keyboard input.
# Screenshots are of the test window only (PrintWindow).
# usage: .\tools\windows_window_test\run.ps1 [-Exe build\windows\Ghest\Ghest.exe] [-Photo chart.jpg] [-Out dir] [-LibrarySliderOnly]
param(
    [string]$Exe,
    [string]$Photo,
    [string]$Out,
    [int]$IdleSeconds = 5,
    [switch]$LibrarySliderOnly
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..").ProviderPath
if (!$Exe) { $Exe = Join-Path $repo 'build\windows\Ghest\Ghest.exe' }
if (!$Out) { $Out = Join-Path $repo 'build\test-windows\window' }
$Exe = (Resolve-Path $Exe).ProviderPath
if ($Photo) { $Photo = (Resolve-Path $Photo).ProviderPath }
New-Item -ItemType Directory -Force $Out | Out-Null
# Run a copy, so the build folder can be replaced while the test runs.
$app = Join-Path $Out 'app'
Remove-Item -Recurse -Force $app -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $app | Out-Null
Get-ChildItem (Split-Path $Exe) | Where-Object { $_.Extension -ne '.pdb' } | Copy-Item -Destination $app -Recurse
$Exe = Join-Path $app (Split-Path $Exe -Leaf)
Write-Host "app copy: $app"
$root = Join-Path $Out 'catalog'
Remove-Item -Recurse -Force $root -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $root | Out-Null

Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @'
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
public static class GW {
    [StructLayout(LayoutKind.Sequential)] public struct POINT { public int X, Y; }
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B;
        public int W { get { return R - L; } } public int H { get { return B - T; } }
        public override string ToString() { return string.Format("{0},{1} {2}x{3}", L, T, W, H); } }
    [StructLayout(LayoutKind.Sequential)] public struct MONITORINFO { public int cbSize; public RECT rcMonitor, rcWork; public int dwFlags; }
    public delegate bool EnumProc(IntPtr h, IntPtr l);
    [DllImport("user32")] public static extern bool EnumWindows(EnumProc p, IntPtr l);
    [DllImport("user32")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
    [DllImport("user32")] public static extern bool IsWindowVisible(IntPtr h);
    [DllImport("user32")] public static extern bool IsWindow(IntPtr h);
    [DllImport("user32")] public static extern bool IsIconic(IntPtr h);
    [DllImport("user32")] public static extern bool IsZoomed(IntPtr h);
    [DllImport("user32")] public static extern IntPtr GetWindow(IntPtr h, uint cmd);
    [DllImport("user32")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
    [DllImport("user32")] public static extern bool GetClientRect(IntPtr h, out RECT r);
    [DllImport("user32")] public static extern bool ClientToScreen(IntPtr h, ref POINT p);
    [DllImport("user32")] public static extern uint GetDpiForWindow(IntPtr h);
    [DllImport("user32")] public static extern IntPtr MonitorFromWindow(IntPtr h, uint f);
    [DllImport("user32")] public static extern bool GetMonitorInfo(IntPtr m, ref MONITORINFO i);
    [DllImport("user32")] public static extern bool PostMessage(IntPtr h, uint m, IntPtr w, IntPtr l);
    [DllImport("user32")] public static extern IntPtr SendMessage(IntPtr h, uint m, IntPtr w, IntPtr l);
    [DllImport("user32")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int w, int hh, uint f);
    [DllImport("user32")] public static extern bool PrintWindow(IntPtr h, IntPtr dc, uint f);
    [DllImport("user32")] public static extern bool SetProcessDpiAwarenessContext(IntPtr c);
    [DllImport("user32")] public static extern int GetWindowLong(IntPtr h, int i);
    [DllImport("dwmapi")] public static extern int DwmGetWindowAttribute(IntPtr h, int a, out RECT r, int n);

    public static IntPtr Find(uint pid) {
        IntPtr found = IntPtr.Zero;
        EnumWindows((h, l) => {
            uint p; GetWindowThreadProcessId(h, out p);
            if (p == pid && IsWindowVisible(h) && GetWindow(h, 4) == IntPtr.Zero) { found = h; return false; }
            return true;
        }, IntPtr.Zero);
        return found;
    }
    public static RECT Rect(IntPtr h) { RECT r; GetWindowRect(h, out r); return r; }
    public static RECT Client(IntPtr h) { RECT r; GetClientRect(h, out r); return r; }
    // Visible bounds without the invisible resize border.
    public static RECT Frame(IntPtr h) { RECT r; if (DwmGetWindowAttribute(h, 9, out r, 16) != 0) GetWindowRect(h, out r); return r; }
    public static MONITORINFO Monitor(IntPtr h) {
        var i = new MONITORINFO(); i.cbSize = Marshal.SizeOf(i);
        GetMonitorInfo(MonitorFromWindow(h, 2), ref i); return i;
    }
    public static IntPtr XY(int x, int y) { return (IntPtr)((y << 16) | (x & 0xFFFF)); }

    // Window content (DWM composed, also the GPU swap chain) to a bitmap.
    public static Bitmap Capture(IntPtr h) {
        RECT r = Rect(h);
        var bmp = new Bitmap(Math.Max(1, r.W), Math.Max(1, r.H), PixelFormat.Format32bppArgb);
        using (var g = Graphics.FromImage(bmp)) {
            IntPtr dc = g.GetHdc();
            PrintWindow(h, dc, 2); // PW_RENDERFULLCONTENT
            g.ReleaseHdc(dc);
        }
        return bmp;
    }
    // Mean luminance, its deviation and the part of pixels that are black.
    public static double[] Stats(Bitmap b, Rectangle area) {
        area.Intersect(new Rectangle(0, 0, b.Width, b.Height));
        if (area.Width <= 0 || area.Height <= 0) return new double[] { 0, 0, 1 };
        var d = b.LockBits(area, ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
        var px = new int[area.Width * area.Height];
        for (int y = 0; y < area.Height; y++) Marshal.Copy(d.Scan0 + y * d.Stride, px, y * area.Width, area.Width);
        b.UnlockBits(d);
        double s = 0, s2 = 0; long black = 0;
        foreach (int p in px) {
            double l = 0.2126 * ((p >> 16) & 255) + 0.7152 * ((p >> 8) & 255) + 0.0722 * (p & 255);
            s += l; s2 += l * l; if (l < 2) black++;
        }
        double n = px.Length, m = s / n;
        return new double[] { m, Math.Sqrt(Math.Max(0, s2 / n - m * m)), black / n };
    }
}
'@
[void][GW]::SetProcessDpiAwarenessContext([IntPtr](-4)) # per monitor v2, real pixels

$WM_CLOSE = 0x10; $WM_KEYDOWN = 0x100; $WM_KEYUP = 0x101; $WM_SYSKEYDOWN = 0x104; $WM_SYSKEYUP = 0x105
$WM_SYSCOMMAND = 0x112; $WM_MOUSEMOVE = 0x200; $WM_LBUTTONDOWN = 0x201; $WM_LBUTTONUP = 0x202
$SC_MAXIMIZE = 0xF030; $SC_MINIMIZE = 0xF020; $WM_NCHITTEST = 0x84; $SC_RESTORE = 0xF120; $SC_CLOSE = 0xF060
$VK_F4 = 0x73; $VK_F11 = 0x7A

$script:results = [System.Collections.Generic.List[object]]::new()
$script:procs = [System.Collections.Generic.List[System.Diagnostics.Process]]::new()
function Check($name, [bool]$ok, $detail) {
    $script:results.Add([pscustomobject]@{ Check = $name; Result = $(if ($ok) { 'PASS' } else { 'FAIL' }); Detail = $detail })
    Write-Host ('{0,-5} {1}: {2}' -f $(if ($ok) { 'ok' } else { 'FAIL' }), $name, $detail)
}
function Note($name, $detail) {
    $script:results.Add([pscustomobject]@{ Check = $name; Result = 'INFO'; Detail = $detail })
    Write-Host ('info  {0}: {1}' -f $name, $detail)
}
function Wait-Until([scriptblock]$cond, [int]$ms = 5000) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    while ($sw.ElapsedMilliseconds -lt $ms) { if (& $cond) { return $true }; Start-Sleep -Milliseconds 50 }
    return [bool](& $cond)
}

# Window frame the app remembers between runs; the test must start from the
# default frame and must not change the user's saved one.
$frameFile = Join-Path $env:LOCALAPPDATA 'Ghest\Ghest.window'
$frameBackup = $null
if (Test-Path $frameFile) { $frameBackup = [IO.File]::ReadAllBytes($frameFile); Remove-Item $frameFile }

Write-Host 'helper ready'

function Start-Ghest {
    $a = @('--root', "`"$root`"")
    if ($Photo -and !$LibrarySliderOnly) { $a += @('--open', "`"$Photo`"") }
    $si = [Diagnostics.ProcessStartInfo]::new($Exe, ($a -join ' '))
    $si.UseShellExecute = $false
    $si.WorkingDirectory = $env:TEMP
    Write-Host "start $Exe $($si.Arguments)"
    $p = [Diagnostics.Process]::Start($si)
    $script:procs.Add($p)
    $h = [IntPtr]::Zero
    $sw = [Diagnostics.Stopwatch]::StartNew()
    while ($sw.ElapsedMilliseconds -lt 20000 -and !$p.HasExited) {
        $h = [GW]::Find([uint32]$p.Id)
        if ($h -ne [IntPtr]::Zero) { break }
        Start-Sleep -Milliseconds 50
    }
    if ($h -eq [IntPtr]::Zero) { throw "No visible window (exited: $($p.HasExited))." }
    Note 'first window' "$($sw.ElapsedMilliseconds) ms after start, pid $($p.Id)"
    return @($p, $h)
}

function Save-Shot($h, $name) {
    $b = [GW]::Capture($h)
    $path = Join-Path $Out "$name.png"
    $b.Save($path, [Drawing.Imaging.ImageFormat]::Png)
    $st = [GW]::Stats($b, [Drawing.Rectangle]::new(0, 0, $b.Width, $b.Height))
    $b.Dispose()
    return [pscustomobject]@{ Path = $path; Mean = $st[0]; Dev = $st[1]; Black = $st[2] }
}
# The whole window has app content, the right and bottom edges too.
function Check-Drawn($h, $name) {
    $b = [GW]::Capture($h)
    $b.Save((Join-Path $Out "$name.png"), [Drawing.Imaging.ImageFormat]::Png)
    $w, $hh = $b.Width, $b.Height
    $all = [GW]::Stats($b, [Drawing.Rectangle]::new(0, 0, $w, $hh))
    $right = [GW]::Stats($b, [Drawing.Rectangle]::new($w - 40, 60, 30, $hh - 120))
    $bottom = [GW]::Stats($b, [Drawing.Rectangle]::new(60, $hh - 30, $w - 120, 20))
    $b.Dispose()
    $ok = $all[1] -gt 3 -and $right[2] -lt 0.9 -and $bottom[2] -lt 0.9
    Check "drawn $name" $ok ('{0}x{1} mean {2:N0} dev {3:N0}, black right {4:P0} bottom {5:P0}' -f $w, $hh, $all[0], $all[1], $right[2], $bottom[2])
}
function Scale($h) { [GW]::GetDpiForWindow($h) / 96.0 }
function Cpu-Percent($p, $seconds) {
    $p.Refresh(); $t0 = $p.TotalProcessorTime
    Start-Sleep -Seconds $seconds
    $p.Refresh(); return ($p.TotalProcessorTime - $t0).TotalMilliseconds / ($seconds * 10.0)
}
function Wait-Exit($p, $name) {
    $ok = $p.WaitForExit(5000)
    Check $name $ok $(if ($ok) { "exit code $($p.ExitCode)" } else { 'still running after 5 s, stopped' })
    if (!$ok) { $p.Kill(); [void]$p.WaitForExit(3000) }
}

function Check-LibrarySlider($h, $state) {
    $kk = Scale $h
    $c = [GW]::Client($h)
    $width = $c.W / $kk
    if ($width -lt 1439) { throw 'Library slider check needs a window at least 1440 points wide.' }
    $origin = [GW+POINT]::new()
    if (![GW]::ClientToScreen($h, [ref]$origin)) { throw 'Cannot get the client origin.' }
    # Empty Library, no right panel: the title strip ends 320 points from
    # the right edge. Search (180), modes (54), size (64), and two 8-point
    # gaps put the slider at width - 634. Check its edges and vertical margins.
    $sx = $width - 634
    $hits = @()
    foreach ($dx in @(1, 32, 63)) {
        foreach ($y in @(6, 20, 34)) {
            $hits += ,@("slider $dx,$y", ($sx + $dx), $y, 1)
        }
    }
    $hits += ,@('free title', 100, 20, 2)
    $hits += ,@('slider gap', ($sx + 68), 20, 2)
    foreach ($i in 0..2) {
        $hits += ,@("caption button $i", ($width - (3 - $i) * 46 + 23), 20, 1)
    }
    if (![GW]::IsZoomed($h)) { $hits += ,@('top resize', ($sx + 32), 2, 12) }
    foreach ($t in $hits) {
        $x = [int]($t[1] * $kk); $y = [int]($t[2] * $kk)
        $ht = [GW]::SendMessage($h, $WM_NCHITTEST, [IntPtr]0, [GW]::XY($origin.X + $x, $origin.Y + $y))
        Check "$state hit $($t[0])" ([int]$ht -eq $t[3]) "client $x,$y hit $ht, want $($t[3])"
    }
}

try {
    if ($LibrarySliderOnly) {
        $p, $h = Start-Ghest
        Start-Sleep -Milliseconds 1500
        $kk = Scale $h
        [void][GW]::SetWindowPos($h, [IntPtr]::Zero, 0, 0, [int](1440 * $kk), [int](720 * $kk), 0x16)
        Start-Sleep -Milliseconds 600
        [void](Save-Shot $h 'library-slider')
        Check-LibrarySlider $h 'normal'
        [void][GW]::PostMessage($h, $WM_SYSCOMMAND, [IntPtr]$SC_MAXIMIZE, [IntPtr]0)
        $ok = Wait-Until { [GW]::IsZoomed($h) }
        Check 'slider maximize' $ok "maximized $([GW]::IsZoomed($h))"
        Start-Sleep -Milliseconds 600
        Check-LibrarySlider $h 'maximized'
        [void][GW]::PostMessage($h, $WM_SYSCOMMAND, [IntPtr]$SC_RESTORE, [IntPtr]0)
        $ok = Wait-Until { -not [GW]::IsZoomed($h) }
        Check 'slider restore' $ok "maximized $([GW]::IsZoomed($h))"
        Start-Sleep -Milliseconds 600
        Check-LibrarySlider $h 'restored'
    } else {
    # Run 1: bounds, redraw, maximize, buttons, full screen, idle, close button.
    $p, $h = Start-Ghest
    Start-Sleep -Milliseconds 1500
    $dpi = [GW]::GetDpiForWindow($h); $k = $dpi / 96.0
    $mi = [GW]::Monitor($h); $work = $mi.rcWork
    $f = [GW]::Frame($h); $r = [GW]::Rect($h); $c = [GW]::Client($h)
    Note 'monitor' "bounds $($mi.rcMonitor) work $work, dpi $dpi"
    Note 'window' ("rect $r frame $f client {0}x{1} = {2:N0}x{3:N0} points, style 0x{4:X8}" -f $c.W, $c.H, ($c.W / $k), ($c.H / $k), [GW]::GetWindowLong($h, -16))
    $fits = $f.L -ge $work.L -and $f.T -ge $work.T -and $f.R -le $work.R -and $f.B -le $work.B
    Check 'first bounds in work area' $fits "frame $f, work $work"
    $need = [int](1440 * $k); $needH = [int](900 * $k)
    if ($need -le $work.W -and $needH -le $work.H) {
        Note 'small screen' "default 1440x900 points needs ${need}x${needH} px and fits this work area; a smaller work area is not tested here"
    }
    Check-Drawn $h 'first'

    # Idle: no redraw loop while nothing changes.
    $idle = Cpu-Percent $p $IdleSeconds
    Check 'idle cpu' ($idle -lt 2) ('{0:N2}% of one core over {1} s' -f $idle, $IdleSeconds)

    # Resize: the swap chain follows the new size.
    $nw = [int](1100 * $k); $nh = [int](720 * $k)
    [void][GW]::SetWindowPos($h, [IntPtr]::Zero, $work.L + 40, $work.T + 40, $nw, $nh, 0x14) # NOZORDER|NOACTIVATE
    Start-Sleep -Milliseconds 700
    $c = [GW]::Client($h)
    Check 'resize' ([math]::Abs($c.W - $nw) -le 2 -and [math]::Abs($c.H - $nh) -le 2) "client $($c.W)x$($c.H), asked ${nw}x${nh}"
    Check-Drawn $h 'resized'
    # The resize woke the event wait; after it the app is idle again.
    $after = Cpu-Percent $p 3
    Check 'idle after resize' ($after -lt 2) ('{0:N2}% of one core over 3 s' -f $after)
    $minW = [int](960 * $k)
    [void][GW]::SetWindowPos($h, [IntPtr]::Zero, 0, 0, [int](400 * $k), [int](300 * $k), 0x16) # NOMOVE|NOZORDER|NOACTIVATE
    Start-Sleep -Milliseconds 400
    $c = [GW]::Client($h)
    Check 'minimum size' ($c.W -ge $minW - 2) "client $($c.W)x$($c.H) after 400x300 points asked, minimum ${minW} px wide"
    [void][GW]::SetWindowPos($h, [IntPtr]::Zero, $work.L + 40, $work.T + 40, $nw, $nh, 0x14)
    Start-Sleep -Milliseconds 400
    $normal = [GW]::Frame($h)

    # Maximize and restore with the system command.
    [void][GW]::PostMessage($h, $WM_SYSCOMMAND, [IntPtr]$SC_MAXIMIZE, [IntPtr]0)
    $ok = Wait-Until { [GW]::IsZoomed($h) }
    Start-Sleep -Milliseconds 600
    $f = [GW]::Frame($h); $r = [GW]::Rect($h)
    Check 'maximize' $ok "frame $f rect $r"
    Check 'maximized fills work area' ($f.L -eq $work.L -and $f.T -eq $work.T -and $f.R -eq $work.R -and $f.B -eq $work.B) "frame $f, work $work"
    Check-Drawn $h 'maximized'
    [void][GW]::PostMessage($h, $WM_SYSCOMMAND, [IntPtr]$SC_RESTORE, [IntPtr]0)
    $ok = Wait-Until { -not [GW]::IsZoomed($h) }
    Start-Sleep -Milliseconds 500
    $f = [GW]::Frame($h)
    Check 'restore' ($ok -and $f.W -eq $normal.W -and $f.H -eq $normal.H) "frame $f, before $normal"

    # Title row buttons. SDL takes the mouse position from the real cursor,
    # so window messages cannot click them; the hit test sets the hover, the
    # redraw shows it. The button actions are the system commands below.
    $kk = Scale $h; $c = [GW]::Client($h); $r = [GW]::Rect($h)
    $base = [GW]::Capture($h); $base.Save((Join-Path $Out 'buttons.png'), [Drawing.Imaging.ImageFormat]::Png)
    foreach ($i in 0..2) {
        $x = [int]($c.W - (3 - $i) * 46 * $kk + 23 * $kk); $y = [int](20 * $kk)
        $ht = [GW]::SendMessage($h, $WM_NCHITTEST, [IntPtr]0, [GW]::XY($r.L + $x, $r.T + $y))
        Start-Sleep -Milliseconds 400
        $b = [GW]::Capture($h)
        $px = $b.GetPixel($x - [int](15 * $kk), [int](6 * $kk)); $px0 = $base.GetPixel($x - [int](15 * $kk), [int](6 * $kk))
        if ($i -eq 2) { $b.Save((Join-Path $Out 'close-hover.png'), [Drawing.Imaging.ImageFormat]::Png) }
        $b.Dispose()
        $name = @('minimize', 'maximize', 'close')[$i]
        Check "$name button hover" ([int]$ht -eq 1 -and $px -ne $px0) "client $x,$y hit $ht, fill $px0 -> $px"
    }
    $base.Dispose()
    $hits = @(@('title drag', [int](100 * $kk), [int](20 * $kk), 2), @('left border', 2, [int](300 * $kk), 10), @('top right corner', ($c.W - 2), 2, 14), @('content', [int]($c.W / 2), [int]($c.H / 2), 1))
    foreach ($t in $hits) {
        $ht = [GW]::SendMessage($h, $WM_NCHITTEST, [IntPtr]0, [GW]::XY($r.L + $t[1], $r.T + $t[2]))
        Check "hit $($t[0])" ([int]$ht -eq $t[3]) "client $($t[1]),$($t[2]) hit $ht, want $($t[3])"
    }
    [void][GW]::PostMessage($h, $WM_SYSCOMMAND, [IntPtr]$SC_MINIMIZE, [IntPtr]0)
    $ok = Wait-Until { [GW]::IsIconic($h) }
    Check 'minimize' $ok "iconic $([GW]::IsIconic($h))"
    if ($ok) {
        $idle = Cpu-Percent $p 2
        Check 'minimized cpu' ($idle -lt 2) ('{0:N2}% of one core over 2 s' -f $idle)
    }
    [void][GW]::PostMessage($h, $WM_SYSCOMMAND, [IntPtr]$SC_RESTORE, [IntPtr]0)
    $ok = Wait-Until { -not [GW]::IsIconic($h) }
    Start-Sleep -Milliseconds 600
    Check 'restore from minimize' $ok "frame $([GW]::Frame($h))"
    Check-Drawn $h 'unminimized'

    # F11 full screen as key messages to the window.
    $mon = $mi.rcMonitor
    [void][GW]::PostMessage($h, $WM_KEYDOWN, [IntPtr]$VK_F11, [IntPtr]0x00570001)
    [void][GW]::PostMessage($h, $WM_KEYUP, [IntPtr]$VK_F11, [IntPtr]0xC0570001)
    $ok = Wait-Until { $f = [GW]::Rect($h); $f.L -eq $mon.L -and $f.T -eq $mon.T -and $f.R -eq $mon.R -and $f.B -eq $mon.B }
    Start-Sleep -Milliseconds 600
    Check 'f11 full screen' $ok "rect $([GW]::Rect($h)), monitor $mon"
    if ($ok) {
        Check-Drawn $h 'fullscreen'
        [void][GW]::PostMessage($h, $WM_KEYDOWN, [IntPtr]$VK_F11, [IntPtr]0x00570001)
        [void][GW]::PostMessage($h, $WM_KEYUP, [IntPtr]$VK_F11, [IntPtr]0xC0570001)
        $ok = Wait-Until { $f = [GW]::Frame($h); $f.W -eq $normal.W -and $f.H -eq $normal.H }
        Start-Sleep -Milliseconds 500
        Check 'f11 leaves full screen' $ok "frame $([GW]::Frame($h)), before $normal"
    }

    [void][GW]::PostMessage($h, $WM_SYSCOMMAND, [IntPtr]$SC_CLOSE, [IntPtr]0)
    Wait-Exit $p 'system close'

    $saved = Test-Path $frameFile
    Note 'saved frame' $(if ($saved) { "$frameFile = $((Get-Content $frameFile -Raw).Trim()) (written also with --root)" } else { 'none' })

    # Run 2: Alt+F4 as the system key messages.
    $p, $h = Start-Ghest
    Start-Sleep -Milliseconds 800
    [void][GW]::PostMessage($h, $WM_SYSKEYDOWN, [IntPtr]$VK_F4, [IntPtr]0x203E0001)
    [void][GW]::PostMessage($h, $WM_SYSKEYUP, [IntPtr]$VK_F4, [IntPtr]0xE03E0001)
    # DefWindowProc acts on Alt+F4 only when Alt is really down, which
    # targeted messages cannot do; then the app gets the same SC_CLOSE as above.
    if ($p.WaitForExit(3000)) { Note 'alt+f4' "exit code $($p.ExitCode)" }
    else {
        Note 'alt+f4' 'posted key messages do not close (no real Alt state); test by hand'
        [void][GW]::PostMessage($h, $WM_CLOSE, [IntPtr]0, [IntPtr]0)
        Wait-Exit $p 'wm_close'
    }
    }
}
catch {
    Check 'run' $false $_.Exception.Message
}
finally {
    foreach ($p in $script:procs) {
        if (!$p.HasExited) {
            $hw = [GW]::Find([uint32]$p.Id)
            if ($hw -ne [IntPtr]::Zero) { [void][GW]::PostMessage($hw, $WM_CLOSE, [IntPtr]0, [IntPtr]0) }
            if (!$p.WaitForExit(5000)) { Stop-Process -Id $p.Id -Force; Write-Host "killed $($p.Id)" }
        }
    }
    if ($frameBackup) { [IO.File]::WriteAllBytes($frameFile, $frameBackup) }
    elseif (Test-Path $frameFile) { Remove-Item $frameFile }
}

$script:results | Export-Csv -NoTypeInformation -Encoding UTF8 (Join-Path $Out 'results.csv')
$fail = @($script:results | Where-Object Result -eq 'FAIL').Count
Write-Host "$fail failed, screenshots in $Out"
exit $(if ($fail) { 1 } else { 0 })
