# Builds the Windows 7 compatible pig binary.
# Go 1.20 is the last Go release that runs on Windows 7.
param(
    [string]$Go = "go",
    [string]$Out = "pig-win7-amd64.exe"
)

$version = & $Go version
if ($LASTEXITCODE -ne 0) {
    Write-Error "Go not found: $Go"
    exit 1
}
if ($version -notmatch 'go1\.20\.') {
    Write-Error "Go 1.20.x is required (the last release supporting Windows 7); found: $version"
    exit 1
}

$env:GOTOOLCHAIN = "local"
& $Go build -mod=readonly -buildvcs=false -trimpath -ldflags "-s -w" -o $Out ./cmd/pig
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
Write-Host "Built $Out with $version"
