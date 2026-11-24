$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$archivePath = Join-Path $projectRoot "sameName_zip.zip"
$temporaryArchivePath = Join-Path $projectRoot "sameName_zip.building.zip"
$temporarySampleRoot = Join-Path ([System.IO.Path]::GetTempPath()) (
    "blocktxm-zip-sample-" + [guid]::NewGuid().ToString("N")
)
$archiveEntries = [ordered]@{}
$maxSampleBytes = 5MB

function Add-ArchiveFile {
    param(
        [Parameter(Mandatory = $true)][string]$SourcePath,
        [Parameter(Mandatory = $true)][string]$ArchivePath
    )

    if (-not (Test-Path -LiteralPath $SourcePath -PathType Leaf)) {
        return
    }

    $resolvedSource = (Resolve-Path -LiteralPath $SourcePath).Path
    $normalizedArchivePath = $ArchivePath.Replace("\", "/").TrimStart("/")
    $filename = [System.IO.Path]::GetFileName($resolvedSource)

    if (
        $normalizedArchivePath -match '(^|/)(\.venv|venv|env|data|models|hf_cache|torch_cache|pip_cache|temp|__pycache__|node_modules|dist|output)(/|$)' -or
        ($filename -match '^(?i:\.env(?:\..*)?)$' -and $filename -ne ".env.example") -or
        $filename -match '(?i)(secret|credential|token)|\.(pem|key|p12|pfx|part|bak)$|\.backup([._-]|$)' -or
        $filename -match '\.(pt|pth|ckpt|safetensors|onnx|bin|mp4|wav|mp3|m4a|mov|avi|mkv|webm)$'
    ) {
        Write-Warning "Excluded potentially private or bulky file: $normalizedArchivePath"
        return
    }

    $archiveEntries[$normalizedArchivePath] = $resolvedSource
}

function Write-SanitizedJson {
    param(
        [Parameter(Mandatory = $true)][string]$SourcePath,
        [Parameter(Mandatory = $true)][string]$DestinationPath,
        [Parameter(Mandatory = $true)][scriptblock]$Sanitize
    )

    $data = Get-Content -LiteralPath $SourcePath -Raw | ConvertFrom-Json
    & $Sanitize $data
    $json = ConvertTo-Json -InputObject $data -Depth 100
    $utf8WithoutBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($DestinationPath, $json, $utf8WithoutBom)
}

$compressionLoaded = $false
try {
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $compressionLoaded = $true

    Get-ChildItem -LiteralPath $projectRoot -File -Force |
        Where-Object {
            $_.Extension -eq ".py" -and
            $_.Name -notmatch '(?i)(backup|\.bak)'
        } |
        ForEach-Object {
            Add-ArchiveFile -SourcePath $_.FullName -ArchivePath $_.Name
        }

    foreach ($directory in @("scripts", "whisperx_full_diarization")) {
        $directoryPath = Join-Path $projectRoot $directory
        if (-not (Test-Path -LiteralPath $directoryPath -PathType Container)) {
            continue
        }

        Get-ChildItem -LiteralPath $directoryPath -File -Force |
            Where-Object {
                $_.Extension -eq ".py" -and
                $_.Name -notmatch '(?i)(backup|\.bak)'
            } |
            ForEach-Object {
                $archivePathForFile = $directory + "/" + $_.Name
                if ($directory -ne "whisperx_full_diarization" -or $_.Name -eq "run_pipeline.py") {
                    Add-ArchiveFile -SourcePath $_.FullName -ArchivePath $archivePathForFile
                }
            }
    }

    foreach ($name in @(".env.example", ".gitignore", "requirements.txt")) {
        Add-ArchiveFile -SourcePath (Join-Path $projectRoot $name) -ArchivePath $name
    }
    Add-ArchiveFile -SourcePath (Join-Path $projectRoot "create_project_zip.ps1") -ArchivePath "create_project_zip.ps1"
    Add-ArchiveFile -SourcePath (Join-Path $projectRoot "file1.txt") -ArchivePath "docs/supported_query_types.txt"

    Get-ChildItem -LiteralPath $projectRoot -File -Force |
        Where-Object { $_.Name -like "README*.md" -or $_.Extension -eq ".pdf" } |
        ForEach-Object {
            Add-ArchiveFile -SourcePath $_.FullName -ArchivePath $_.Name
        }

    $frontendRoot = Join-Path $projectRoot "frontend"
    if (Test-Path -LiteralPath $frontendRoot -PathType Container) {
        Get-ChildItem -LiteralPath $frontendRoot -Recurse -File -Force |
            Where-Object {
                $_.FullName -notmatch '\\(node_modules|dist|\.vite|__pycache__)\\' -and
                $_.Name -notmatch '^(?i:\.env(?:\..*)?)$|(?i)(secret|credential|token)|\.(pem|key|p12|pfx|part|bak)$|\.backup([._-]|$)|\.(mp4|wav|mp3|m4a|mov|avi|mkv|webm)$'
            } |
            ForEach-Object {
                $relativePath = $_.FullName.Substring($projectRoot.Length).TrimStart("\")
                Add-ArchiveFile -SourcePath $_.FullName -ArchivePath $relativePath
            }
    }

    $recordingsRoot = Join-Path $projectRoot "data\recordings"
    $sample = $null
    if (Test-Path -LiteralPath $recordingsRoot -PathType Container) {
        foreach ($candidate in Get-ChildItem -LiteralPath $recordingsRoot -Directory -Force) {
            $transcriptPath = Join-Path $candidate.FullName "transcripts\diarized_transcript.json"
            $passagesPath = Join-Path $candidate.FullName "transcripts\searchable_passages.json"
            $embeddingMetadataPath = Join-Path $candidate.FullName "embeddings\embedding_metadata.json"
            $embeddingPath = Join-Path $candidate.FullName "embeddings\embeddings.npy"
            $recordingMetadataPath = Join-Path $candidate.FullName "metadata.json"

            if (
                (Test-Path -LiteralPath $transcriptPath -PathType Leaf) -and
                (Test-Path -LiteralPath $passagesPath -PathType Leaf) -and
                (Test-Path -LiteralPath $embeddingMetadataPath -PathType Leaf) -and
                (Test-Path -LiteralPath $recordingMetadataPath -PathType Leaf)
            ) {
                try {
                    $transcript = Get-Content -LiteralPath $transcriptPath -Raw | ConvertFrom-Json
                    $totalBytes = (Get-Item -LiteralPath $transcriptPath).Length +
                        (Get-Item -LiteralPath $passagesPath).Length +
                        (Get-Item -LiteralPath $embeddingMetadataPath).Length +
                        (Get-Item -LiteralPath $recordingMetadataPath).Length
                    if (Test-Path -LiteralPath $embeddingPath -PathType Leaf) {
                        $totalBytes += (Get-Item -LiteralPath $embeddingPath).Length
                    }

                    if ($transcript.validation.valid -and $transcript.conversation.Count -gt 0 -and $totalBytes -le $maxSampleBytes) {
                        $sample = [pscustomobject]@{
                            Directory = $candidate.FullName
                            Id = $candidate.Name
                            Transcript = $transcriptPath
                            Passages = $passagesPath
                            EmbeddingMetadata = $embeddingMetadataPath
                            Embedding = $embeddingPath
                            RecordingMetadata = $recordingMetadataPath
                        }
                        break
                    }
                }
                catch {
                    Write-Warning "Skipping invalid sample output in $($candidate.Name): $($_.Exception.Message)"
                }
            }
        }
    }

    if ($sample) {
        New-Item -ItemType Directory -Path $temporarySampleRoot -Force | Out-Null
        $safeSampleRoot = "samples/meeting-$($sample.Id)"

        Add-ArchiveFile -SourcePath $sample.Transcript -ArchivePath "$safeSampleRoot/transcripts/diarized_transcript.json"

        $safePassagesPath = Join-Path $temporarySampleRoot "searchable_passages.json"
        Write-SanitizedJson -SourcePath $sample.Passages -DestinationPath $safePassagesPath -Sanitize {
            param($data)
            $data.source_transcript = "transcripts/diarized_transcript.json"
        }
        Add-ArchiveFile -SourcePath $safePassagesPath -ArchivePath "$safeSampleRoot/transcripts/searchable_passages.json"

        $safeEmbeddingMetadataPath = Join-Path $temporarySampleRoot "embedding_metadata.json"
        Write-SanitizedJson -SourcePath $sample.EmbeddingMetadata -DestinationPath $safeEmbeddingMetadataPath -Sanitize {
            param($data)
            $data.source_file = "transcripts/searchable_passages.json"
        }
        Add-ArchiveFile -SourcePath $safeEmbeddingMetadataPath -ArchivePath "$safeSampleRoot/embeddings/embedding_metadata.json"

        $safeRecordingMetadataPath = Join-Path $temporarySampleRoot "recording_metadata.json"
        Write-SanitizedJson -SourcePath $sample.RecordingMetadata -DestinationPath $safeRecordingMetadataPath -Sanitize {
            param($data)
            $data.mp4.path = "<excluded original video>"
            if ($data.original_transcript.path) {
                $data.original_transcript.path = "<excluded original transcript>"
            }
        }
        Add-ArchiveFile -SourcePath $safeRecordingMetadataPath -ArchivePath "$safeSampleRoot/metadata.json"

        if (
            (Test-Path -LiteralPath $sample.Embedding -PathType Leaf) -and
            (Get-Item -LiteralPath $sample.Embedding).Length -le 1MB
        ) {
            Add-ArchiveFile -SourcePath $sample.Embedding -ArchivePath "$safeSampleRoot/embeddings/embeddings.npy"
        }
    }
    else {
        Write-Warning "No validated, reasonably sized processed transcript sample was found; the ZIP will contain source files only."
    }

    if (Test-Path -LiteralPath $temporaryArchivePath) {
        Remove-Item -LiteralPath $temporaryArchivePath -Force
    }

    $archive = [System.IO.Compression.ZipFile]::Open(
        $temporaryArchivePath,
        [System.IO.Compression.ZipArchiveMode]::Create
    )
    try {
        foreach ($entry in $archiveEntries.GetEnumerator()) {
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $archive,
                $entry.Value,
                $entry.Key,
                [System.IO.Compression.CompressionLevel]::Optimal
            ) | Out-Null
        }

        $sampleNote = @"
Processed transcript and embedding sample.
This sample includes real meeting transcript text. Review it for confidential information before sharing the ZIP.
Original recordings, audio, model files, caches, virtual environments, and credentials are excluded.
"@
        $noteEntry = $archive.CreateEntry("samples/README.txt")
        $noteWriter = New-Object System.IO.StreamWriter($noteEntry.Open(), (New-Object System.Text.UTF8Encoding($false)))
        try {
            $noteWriter.Write($sampleNote)
        }
        finally {
            $noteWriter.Dispose()
        }
    }
    finally {
        $archive.Dispose()
    }

    $verification = [System.IO.Compression.ZipFile]::OpenRead($temporaryArchivePath)
    try {
        $entries = @($verification.Entries)
        $blockedEntries = @(
            $entries | Where-Object {
                $_.FullName -match '(^|/)(\.venv|venv|env|data|models|hf_cache|torch_cache|pip_cache|temp|__pycache__|node_modules|dist|output)(/|$)' -or
                (($_.FullName -match '(^|/)\.env(?:\.[^/]+)?$') -and $_.FullName -ne ".env.example") -or
                $_.FullName -match '(?i)(secret|credential|token)|\.(pem|key|p12|pfx|part|bak)$|\.backup([._-]|$)|\.(pt|pth|ckpt|safetensors|onnx|bin|mp4|wav|mp3|m4a|mov|avi|mkv|webm)$' -or
                $_.FullName.Contains("\")
            }
        )
        if ($blockedEntries.Count -gt 0) {
            throw "ZIP verification found excluded files: $($blockedEntries.FullName -join ', ')"
        }

        $requiredEntries = @("app.py", "requirements.txt", "README_SETUP.md", "create_project_zip.ps1", "docs/supported_query_types.txt", "frontend/src/App.jsx", "whisperx_full_diarization/run_pipeline.py")
        foreach ($required in $requiredEntries) {
            if (-not ($entries | Where-Object { $_.FullName -eq $required })) {
                throw "ZIP is missing required project file: $required"
            }
        }
        if ($sample -and -not ($entries | Where-Object { $_.FullName -eq "$safeSampleRoot/transcripts/diarized_transcript.json" })) {
            throw "ZIP is missing the selected processed transcript sample."
        }
    }
    finally {
        $verification.Dispose()
    }

    if (Test-Path -LiteralPath $archivePath) {
        Remove-Item -LiteralPath $archivePath -Force
    }
    Move-Item -LiteralPath $temporaryArchivePath -Destination $archivePath

    $archiveInfo = Get-Item -LiteralPath $archivePath
    Write-Host "Created and verified: $($archiveInfo.FullName)"
    Write-Host "Files included: $($archiveEntries.Count + 1)"
    Write-Host "Archive size: $([math]::Round($archiveInfo.Length / 1MB, 2)) MB"
    if ($sample) {
        Write-Host "Included validated transcript and metadata sample: $($sample.Id)"
        Write-Warning "The sample contains real meeting text; review it before sharing."
    }
}
catch {
    if (Test-Path -LiteralPath $temporaryArchivePath) {
        Remove-Item -LiteralPath $temporaryArchivePath -Force
    }
    throw
}
finally {
    if (Test-Path -LiteralPath $temporarySampleRoot) {
        Remove-Item -LiteralPath $temporarySampleRoot -Recurse -Force
    }
}
