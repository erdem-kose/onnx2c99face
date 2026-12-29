<#
.SYNOPSIS
  Downloads a portable CMake into <repo>\.toolchain\cmake for temporary,
  repo-local use (companion to get-mingw.ps1; nothing installed system-wide).

.NOTES
  Source: official Kitware releases (github.com/Kitware/CMake). The script
  asks the GitHub API for the latest release and falls back to a pinned URL.
#>

$ErrorActionPreference = 'Stop'

$RepoRoot     = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$ToolchainDir = Join-Path $RepoRoot '.toolchain'
$CMakeDir     = Join-Path $ToolchainDir 'cmake'
$CMakeExe     = Join-Path $CMakeDir 'bin\cmake.exe'

if (Test-Path $CMakeExe) {
    Write-Host "CMake already present: $CMakeExe"
    & $CMakeExe --version | Select-Object -First 1
    exit 0
}

New-Item -ItemType Directory -Force $ToolchainDir | Out-Null

$FallbackUrl = 'https://github.com/Kitware/CMake/releases/download/v3.31.6/cmake-3.31.6-windows-x86_64.zip'

$ZipUrl = $null
try {
    Write-Host 'Querying GitHub for the latest CMake release...'
    $rel = Invoke-RestMethod -Uri 'https://api.github.com/repos/Kitware/CMake/releases/latest' -UseBasicParsing
    $asset = $rel.assets |
        Where-Object { $_.name -match '^cmake-[\d.]+-windows-x86_64\.zip$' } |
        Select-Object -First 1
    if ($asset) { $ZipUrl = $asset.browser_download_url }
} catch {
    Write-Warning "GitHub API lookup failed ($($_.Exception.Message)); using pinned URL."
}
if (-not $ZipUrl) { $ZipUrl = $FallbackUrl }

$ZipPath = Join-Path $ToolchainDir 'cmake.zip'
Write-Host "Downloading: $ZipUrl"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Invoke-WebRequest -Uri $ZipUrl -OutFile $ZipPath -UseBasicParsing

Write-Host "Extracting to $ToolchainDir ..."
Expand-Archive -Path $ZipPath -DestinationPath $ToolchainDir -Force
Remove-Item $ZipPath -Force

# The zip contains a versioned top-level folder; normalize it to 'cmake'.
if (-not (Test-Path $CMakeExe)) {
    $extracted = Get-ChildItem $ToolchainDir -Directory |
        Where-Object { $_.Name -match '^cmake-[\d.]+-windows-x86_64$' } |
        Select-Object -First 1
    if ($extracted) {
        Move-Item $extracted.FullName $CMakeDir
    }
}
if (-not (Test-Path $CMakeExe)) {
    throw "Extraction finished but $CMakeExe was not found - archive layout unexpected."
}

Write-Host ''
Write-Host "CMake ready at: $CMakeDir"
& $CMakeExe --version | Select-Object -First 1
