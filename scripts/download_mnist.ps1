# Downloads the four MNIST files into .\data and unzips them.
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\download_mnist.ps1
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # makes downloads much faster

$base  = "https://ossci-datasets.s3.amazonaws.com/mnist"
$files = @(
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte"
)

$dataDir = Join-Path (Get-Location) "data"
New-Item -ItemType Directory -Force -Path $dataDir | Out-Null

foreach ($f in $files) {
    $outPath = Join-Path $dataDir $f
    if (Test-Path $outPath) {
        Write-Host "$f already exists, skipping"
        continue
    }
    $gzPath = "$outPath.gz"
    Write-Host "Downloading $f..."
    Invoke-WebRequest -Uri "$base/$f.gz" -OutFile $gzPath

    # Unzip the .gz file
    $inStream  = [System.IO.File]::OpenRead($gzPath)
    $gzip      = New-Object System.IO.Compression.GZipStream($inStream, [System.IO.Compression.CompressionMode]::Decompress)
    $outStream = [System.IO.File]::Create($outPath)
    $gzip.CopyTo($outStream)
    $outStream.Dispose(); $gzip.Dispose(); $inStream.Dispose()

    Remove-Item $gzPath
}

Write-Host "Done! Files are in .\data:"
Get-ChildItem $dataDir | Select-Object Name, Length