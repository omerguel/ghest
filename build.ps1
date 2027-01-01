# Builds Ghest with the newest Blood. For the modes: .\build.ps1 help
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if ("$args" -eq 'clean all') {
        'build', '.blood' | Where-Object { Test-Path $_ } | Remove-Item -Recurse -Force
        exit 0
    }
    $root = "$env:LOCALAPPDATA\Programs\Blood"
    $env:PATH = "$root\bin;$env:PATH"
    $install = !(Test-Path "$root\bin\blood.exe")
    if (!$install) {
        # 1: there is a newer version. Without a network the installed version builds.
        & blood update --check | Out-Null
        $install = $LASTEXITCODE -eq 1
    }
    if ($install) {
        $script = Invoke-RestMethod 'https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.ps1'
        & ([scriptblock]::Create($script)) -NoPathUpdate
    }
    # The packages of Blood have the version of the compiler.
    $version = ((& blood --version) | Select-Object -First 1).Split(' ')[1]
    if (!(Select-String -Path package.lock -SimpleMatch "refs/tags/v$version`"" -Quiet)) { & blood pkg update }
    & blood run build.main '--' @args
} finally { Pop-Location }
exit $LASTEXITCODE
