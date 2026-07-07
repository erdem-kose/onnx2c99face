<#
.SYNOPSIS
  Configures and builds onnx2c99 with CMake. If a repo-local MinGW toolchain
  exists in .toolchain\mingw64 (see get-mingw.ps1) it is prepended to PATH
  for this process only.

.PARAMETER Clean
  Remove the build directory before configuring.
#>
param(
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
$BuildDir = Join-Path $RepoRoot 'build'
$MingwBin = Join-Path $RepoRoot '.toolchain\mingw64\bin'
$CMakeBin = Join-Path $RepoRoot '.toolchain\cmake\bin'

if (Test-Path (Join-Path $MingwBin 'gcc.exe')) {
    Write-Host "Using repo-local MinGW: $MingwBin"
    $env:PATH = "$MingwBin;$env:PATH"
} elseif (-not (Get-Command gcc -ErrorAction SilentlyContinue)) {
    Write-Error 'No gcc found. Run scripts\get-mingw.ps1 first, or install a C compiler.'
}

if (Test-Path (Join-Path $CMakeBin 'cmake.exe')) {
    Write-Host "Using repo-local CMake: $CMakeBin"
    $env:PATH = "$CMakeBin;$env:PATH"
} elseif (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    Write-Error 'No cmake found. Run scripts\get-cmake.ps1 first, or install CMake.'
}

if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}

cmake -S $RepoRoot -B $BuildDir -G 'MinGW Makefiles' -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

cmake --build $BuildDir --parallel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ''
Write-Host "Build OK: $(Join-Path $BuildDir 'onnx2c99.exe')"
