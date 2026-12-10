param(
    [Parameter(Mandatory = $true)]
    [string]$SpaceRemote,
    [switch]$Push
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$stage = Join-Path ([System.IO.Path]::GetTempPath()) ("olfactomap-hf-space-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $stage | Out-Null

try {
    $paths = @("Dockerfile", ".dockerignore", "requirements/docker-cpu.txt", "smell", "configs", "artifacts/reports", "scripts/hf_entrypoint.sh")
    foreach ($relative in $paths) {
        $source = Join-Path $repoRoot $relative
        $destination = Join-Path $stage $relative
        $parent = Split-Path -Parent $destination
        if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
        Copy-Item -LiteralPath $source -Destination $destination -Recurse -Force
    }
    Copy-Item -LiteralPath (Join-Path $repoRoot "deploy/hf-space/README.md") -Destination (Join-Path $stage "README.md")

    $entrypoint = Join-Path $stage "scripts/hf_entrypoint.sh"
    $bytes = [System.IO.File]::ReadAllBytes($entrypoint)
    if ([Array]::IndexOf($bytes, [byte]13) -ge 0) { throw "scripts/hf_entrypoint.sh contains CRLF bytes; expected LF only." }
    $text = [System.IO.File]::ReadAllText($entrypoint, [System.Text.Encoding]::UTF8)
    [System.IO.File]::WriteAllText($entrypoint, $text, [System.Text.UTF8Encoding]::new($false))

    if ($Push) {
        git -C $stage init --initial-branch=main
        git -C $stage add --all
        git -C $stage -c user.name="OlfactoMap deploy" -c user.email="deploy@olfactomap.invalid" commit -m "Deploy OlfactoMap API v1.0.0"
        git -C $stage remote add origin $SpaceRemote
        git -C $stage push --force origin HEAD:main
    } else {
        Write-Output "HF Space staging directory: $stage"
        Write-Output "Review the staged files, then rerun with -Push to publish."
    }
} catch {
    Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    throw
}
