<#
.SYNOPSIS
  Downloads a portable MinGW-w64 (GCC, UCRT runtime) toolchain into
  <repo>\.toolchain\mingw64 for temporary, repo-local use.

  Nothing is installed system-wide and PATH is not modified permanently;
  scripts\windows\build.ps1 prepends the toolchain to PATH for its own process only.
  Delete the .toolchain directory to remove everything.

.NOTES
  Source: WinLibs standalone builds (https://winlibs.com /
  github.com/brechtsanders/winlibs_mingw). The script asks the GitHub API for
  the latest release and falls back to a pinned URL if the API is unreachable.
#>

$ErrorActionPreference = 'Stop'

$RepoRoot     = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$ToolchainDir = Join-Path $RepoRoot '.toolchain'
$MingwDir     = Join-Path $ToolchainDir 'mingw64'
$Gcc          = Join-Path $MingwDir 'bin\gcc.exe'

if (Test-Path $Gcc) {
    Write-Host "MinGW already present: $Gcc"
    & $Gcc --version | Select-Object -First 1
    exit 0
}

New-Item -ItemType Directory -Force $ToolchainDir | Out-Null

# Pinned fallback in case the GitHub API lookup fails.
$FallbackUrl = 'https://github.com/brechtsanders/winlibs_mingw/releases/download/14.2.0posix-19.1.1-12.0.0-ucrt-r2/winlibs-x86_64-posix-seh-gcc-14.2.0-mingw-w64ucrt-12.0.0-r2.zip'

$ZipUrl = $null
try {
    Write-Host 'Querying GitHub for the latest WinLibs MinGW-w64 release...'
    $rel = Invoke-RestMethod -Uri 'https://api.github.com/repos/brechtsanders/winlibs_mingw/releases/latest' -UseBasicParsing
    $asset = $rel.assets |
        Where-Object { $_.name -match '^winlibs-x86_64-posix-seh-gcc-.*ucrt.*\.zip$' -and $_.name -notmatch 'llvm' } |
        Select-Object -First 1
    if ($asset) { $ZipUrl = $asset.browser_download_url }
} catch {
    Write-Warning "GitHub API lookup failed ($($_.Exception.Message)); using pinned URL."
}
if (-not $ZipUrl) { $ZipUrl = $FallbackUrl }

$ZipPath = Join-Path $ToolchainDir 'mingw64.zip'
Write-Host "Downloading: $ZipUrl"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Invoke-WebRequest -Uri $ZipUrl -OutFile $ZipPath -UseBasicParsing

Write-Host "Extracting to $ToolchainDir ..."
Expand-Archive -Path $ZipPath -DestinationPath $ToolchainDir -Force
Remove-Item $ZipPath -Force

# WinLibs zips contain a top-level 'mingw64' folder; verify it landed.
if (-not (Test-Path $Gcc)) {
    throw "Extraction finished but $Gcc was not found - archive layout unexpected."
}

Write-Host ''
Write-Host "MinGW-w64 ready at: $MingwDir"
& $Gcc --version | Select-Object -First 1
Write-Host ''
Write-Host 'Next: powershell -ExecutionPolicy Bypass -File scripts\windows\build.ps1'
