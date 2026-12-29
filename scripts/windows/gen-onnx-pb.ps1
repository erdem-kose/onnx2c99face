<#
.SYNOPSIS
  Regenerates src/onnx.pb-c.{c,h} from the official ONNX protobuf schema.

  Run this to update to a newer ONNX schema (pass -OnnxTag) or to a newer
  protoc/protoc-gen-c. The generated files are committed, so normal builds
  never need this script or any protobuf tooling.

  protoc and protoc-gen-c are fetched as prebuilt MSYS2 package archives
  into <repo>\.toolchain\protoc-c (repo-local, nothing installed
  system-wide; requires the Windows 10+ built-in tar with zstd support).

.PARAMETER OnnxTag
  Git tag of onnx/onnx to take onnx.proto3 from (default: v1.22.0).

.NOTES
  When updating, keep these three in sync:
   - $Packages below: pick current versions from
     https://packages.msys2.org (protobuf-c, protobuf, abseil-cpp,
     gcc-libs, libwinpthread, zlib). protoc-gen-c and protoc must come
     from the same snapshot or they will refuse to load/run together.
   - third_party/protobuf-c/protobuf-c.{c,h}: the vendored runtime must be
     the same or a newer protobuf-c version than protoc-gen-c
     (https://github.com/protobuf-c/protobuf-c/releases).
   - -OnnxTag: the ONNX schema version. onnx.proto3 is highly
     backward-compatible; regenerating with a newer tag mainly adds new
     optional fields.
#>
param(
    [string]$OnnxTag = 'v1.22.0'
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$WorkDir  = Join-Path $RepoRoot '.toolchain\protoc-c'
$Mirror   = 'https://mirror.msys2.org/mingw/mingw64'

# Pinned MSYS2 mingw64 packages providing protoc.exe + protoc-gen-c.exe and
# their runtime DLLs. Update together (see NOTES above).
$Packages = @(
    'mingw-w64-x86_64-protobuf-c-1.5.2-10-any.pkg.tar.zst'
    'mingw-w64-x86_64-protobuf-35.1-1-any.pkg.tar.zst'
    'mingw-w64-x86_64-abseil-cpp-20260526.0-1-any.pkg.tar.zst'
    'mingw-w64-x86_64-gcc-libs-16.1.0-5-any.pkg.tar.zst'
    'mingw-w64-x86_64-libwinpthread-14.0.0.r150.g6b5798fd4-1-any.pkg.tar.zst'
    'mingw-w64-x86_64-zlib-1.3.2-2-any.pkg.tar.zst'
)

$Protoc    = Join-Path $WorkDir 'mingw64\bin\protoc.exe'
$ProtocGen = Join-Path $WorkDir 'mingw64\bin\protoc-gen-c.exe'

[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
New-Item -ItemType Directory -Force $WorkDir | Out-Null

if (-not (Test-Path $Protoc) -or -not (Test-Path $ProtocGen)) {
    foreach ($p in $Packages) {
        Write-Host "Fetching $p"
        Invoke-WebRequest -Uri "$Mirror/$p" -OutFile "$WorkDir\$p" -UseBasicParsing
        tar -xf "$WorkDir\$p" -C $WorkDir
        if ($LASTEXITCODE -ne 0) { throw "tar failed extracting $p" }
        Remove-Item "$WorkDir\$p"
    }
}
& $Protoc --version

# onnx.proto3 is the proto3-syntax copy of the ONNX schema; saved as
# onnx.proto so the generated files are named onnx.pb-c.*.
$ProtoUrl = "https://raw.githubusercontent.com/onnx/onnx/$OnnxTag/onnx/onnx.proto3"
Write-Host "Fetching $ProtoUrl"
Invoke-WebRequest -Uri $ProtoUrl -OutFile "$WorkDir\onnx.proto" -UseBasicParsing

& $Protoc "--plugin=protoc-gen-c=$ProtocGen" "-I$WorkDir" `
    "--c_out=$RepoRoot\src" "$WorkDir\onnx.proto"
if ($LASTEXITCODE -ne 0) { throw 'protoc failed' }

Write-Host ''
Write-Host "Regenerated src\onnx.pb-c.c / src\onnx.pb-c.h from ONNX $OnnxTag"
Write-Host 'Rebuild and run ctest before committing the result.'
