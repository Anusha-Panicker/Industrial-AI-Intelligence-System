
$ErrorActionPreference = "Stop"

$sevenZip = "$env:ProgramFiles\7-Zip\7z.exe"

$archiveDirectory = Join-Path $PSScriptRoot "..\data\raw\paderborn\archives"
$extractDirectory = Join-Path $PSScriptRoot "..\data\raw\paderborn\extracted"

if (-not (Test-Path $sevenZip)) {
    throw "7-Zip executable not found: $sevenZip"
}

if (-not (Test-Path $archiveDirectory)) {
    throw "Archive directory not found: $archiveDirectory"
}

New-Item -ItemType Directory -Force -Path $extractDirectory |
    Out-Null

$archives = Get-ChildItem $archiveDirectory -Filter "*.rar" -File |
    Sort-Object Name

if ($archives.Count -ne 32) {
    throw "Expected 32 archives, but found $($archives.Count)."
}

foreach ($archive in $archives) {
    $bearingId = $archive.BaseName
    $destination = Join-Path $extractDirectory $bearingId

    if (Test-Path $destination) {
        if ((Get-ChildItem $destination -Force | Measure-Object).Count -gt 0) {
            throw "Destination already contains files: $destination. Inspect it before rerunning."
        }
    }
    else {
        New-Item -ItemType Directory -Path $destination |
            Out-Null
    }

    Write-Host "`nExtracting $($archive.Name) ..."

    & $sevenZip x $archive.FullName "-o$destination" -y

    if ($LASTEXITCODE -ne 0) {
        throw "Extraction failed for $($archive.Name)."
    }

    Write-Host "Successfully extracted $bearingId"
}

Write-Host "`nAll 32 bearing archives extracted successfully."
