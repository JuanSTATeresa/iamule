# Tests sign-release.ps1: every Windows x64 file it signs must be the one built here. No
# network and no real key: a stub gh serves a release from a temp folder, a stub minisign
# only says its version, and the answer to the prompt is always no.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File test-sign-release.ps1
$script = Join-Path (Split-Path (Split-Path $PSScriptRoot)) 'sign-release.ps1'
$root = Join-Path $env:TEMP "IAMule sign test $PID"
$dist = Join-Path $root 'dist'
$served = Join-Path $root 'served'
$zip = 'iamule-0.0.0-windows-x64.zip'
$setup = 'iamule-0.0.0-windows-x64-setup.exe'
$arm = 'iamule-0.0.0-windows-arm64.zip'
$checks = 0

# What release.bat left in dist and what the release serves, with a SHA256SUMS that
# matches what it serves; returns what the script says.
function Sign([hashtable]$built, [hashtable]$release) {
    Remove-Item -LiteralPath $dist, $served -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force $dist, $served | Out-Null
    foreach ($name in $built.Keys) { Set-Content -LiteralPath (Join-Path $dist $name) $built[$name] }
    $sums = foreach ($name in $release.Keys) {
        $file = Join-Path $served $name
        Set-Content -LiteralPath $file $release[$name]
        "$((Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLower())  $name"
    }
    [IO.File]::WriteAllLines((Join-Path $served 'SHA256SUMS'), [string[]]$sums)
    [IO.File]::WriteAllLines((Join-Path $root 'assets.txt'), [string[]](@($release.Keys) + 'SHA256SUMS'))
    'no' | & powershell -NoProfile -ExecutionPolicy Bypass -File $script -Tag v0.0.0 -Repo nobody/nothing `
        -SecretKey (Join-Path $root 'key') -Minisign (Join-Path $root 'minisign.cmd') -LocalDir $dist -NoUpload 2>&1 |
        Out-String -Width 4096 | ForEach-Object { $_ -replace "`r?`n", '' }
}
function Check([string]$name, [bool]$passed, [string]$said) {
    if (-not $passed) {
        Write-Host "FAIL: $name"
        Write-Host $said
        $script:failed = $true
        throw 'check failed'
    }
    $script:checks++
}

$path = $env:Path
try {
    New-Item -ItemType Directory -Force $root | Out-Null
    Set-Content -LiteralPath (Join-Path $root 'key') 'not a key'
    Set-Content -LiteralPath (Join-Path $root 'minisign.cmd') '@echo minisign 2.0'
    Set-Content -LiteralPath (Join-Path $root 'gh.cmd') @(
        '@echo off',
        'if "%2"=="download" (copy /y "%~dp0served\%~7" "%~9\%~7" >nul & exit /b)',
        'type "%~dp0assets.txt"')
    $env:Path = "$root;$path"
    if ((Get-Command gh).Source -ne (Join-Path $root 'gh.cmd')) { throw 'the stub gh is not the one found' }

    $ours = @{ $zip = 'zip'; $setup = 'setup' }
    $said = Sign $ours @{ $zip = 'zip'; $setup = 'another setup' }
    Check 'a_replaced_setup_exe_is_not_signed' ($said.Contains($setup) -and $said.Contains('is not the one in') -and -not $said.Contains('Sign this list') -and -not $said.Contains('every file checked')) $said
    $said = Sign @{ $zip = 'zip' } $ours
    Check 'a_setup_exe_that_was_not_built_here_is_not_signed' ($said.Contains("no $setup in") -and -not $said.Contains('every file checked')) $said
    # The arm64 archive is built elsewhere: nothing here to compare it with.
    $said = Sign $ours @{ $zip = 'zip'; $setup = 'setup'; $arm = 'arm' }
    Check 'what_was_built_here_reaches_the_question' ($said.Contains('every file checked') -and $said.Contains('not signed')) $said
} finally {
    $env:Path = $path
    Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue
    Get-ChildItem -LiteralPath $env:TEMP -Directory -Filter 'iamule-sign-v0.0.0-*' | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}
if (-not $failed) { Write-Host "$checks checks ok" }
