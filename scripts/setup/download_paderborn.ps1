
$ErrorActionPreference = "Stop"

$baseUrl = "https://groups.uni-paderborn.de/kat/BearingDataCenter"
$downloadDirectory = Join-Path $PSScriptRoot "..\data\raw\paderborn\archives"

$bearings = @(
    "K001", "K002", "K003", "K004", "K005", "K006",
    "KA01", "KA03", "KA04", "KA05", "KA06", "KA07",
    "KA08", "KA09", "KA15", "KA16", "KA22", "KA30",
    "KB23", "KB24", "KB27",
    "KI01", "KI03", "KI04", "KI05", "KI07", "KI08",
    "KI14", "KI16", "KI17", "KI18", "KI21"
)

New-Item -ItemType Directory -Force -Path $downloadDirectory |
    Out-Null

if (-not (Get-Command curl.exe -ErrorAction SilentlyContinue)) {
    throw "curl.exe was not found. Check that Windows curl is installed."
}

Write-Host "Starting Paderborn dataset download..."
Write-Host "Destination: $downloadDirectory"
Write-Host "Total archives: $($bearings.Count)"

foreach ($bearing in $bearings) {
    $fileName = "$bearing.rar"
    $destination = Join-Path $downloadDirectory $fileName
    $url = "$baseUrl/$fileName"

    Write-Host "`nDownloading $fileName ..."

    & curl.exe `
        --fail `
        --location `
        --retry 3 `
        --retry-delay 2 `
        --continue-at - `
        --output $destination `
        $url

    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Download failed for $fileName. You can rerun this script to resume."
        throw "Download stopped at $fileName."
    }

    if (-not (Test-Path $destination) -or
        (Get-Item $destination).Length -eq 0) {
        throw "Downloaded file is missing or empty: $fileName"
    }

    $sizeMB = [math]::Round(
        (Get-Item $destination).Length / 1MB, 2
    )

    Write-Host "Completed: $fileName ($sizeMB MB)"
}

Write-Host "`nAll 32 archive downloads completed."
