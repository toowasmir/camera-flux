# Brings a newer camera-flux. Started by the user with update.bat; nothing looks for updates by itself.
# Never touches input\, output\, weights\, .venv\, .tools\ or files that did not come with the program.
param(
    [switch]$NonInteractive,
    [switch]$WriteManifest,   # for developers: rewrite scripts\shipped.txt from git
    [string]$VersionUrl = 'https://raw.githubusercontent.com/toowasmir/camera-flux/main/camera_flux/__init__.py',
    [string]$ArchiveUrl = 'https://github.com/toowasmir/camera-flux/archive/refs/heads/main.zip'
)

. (Join-Path $PSScriptRoot 'common.ps1')

$Manifest = 'scripts/shipped.txt'

function Get-VersionFrom([string]$Path) {
    if ((Test-Path -LiteralPath $Path) -and ((Get-Content -LiteralPath $Path -Raw) -match '__version__\s*=\s*"(\d+(\.\d+){1,3})"')) {
        return [version]$Matches[1]
    }
    return [version]'0.0'
}

function Test-OwnPath([string]$Relative) {
    # True for a path the updater may write or delete.
    if (-not $Relative -or $Relative -match '^[/\\]|:|(^|[/\\])\.\.([/\\]|$)') { return $false }
    # ToLowerInvariant: on a Turkish PC "INPUT" does not match "input" case-insensitively.
    $first = ($Relative -split '[/\\]')[0].ToLowerInvariant()
    return @('input', 'output', 'weights', '.venv', '.tools', '.git', 'kept-changes') -notcontains $first
}

function Get-ArchiveProblem([string]$Folder) {
    foreach ($name in 'main.py', 'camera_flux\__init__.py', 'requirements\torch.txt', 'scripts\install.ps1', 'scripts\update.ps1') {
        if (-not (Test-Path -LiteralPath (Join-Path $Folder $name))) { return "$name is missing" }
    }
    if ((Get-Content -LiteralPath (Join-Path $Folder 'camera_flux\__init__.py') -Raw) -notmatch '^"""camera-flux:') { return 'another program' }
    return ''
}

function Read-Manifest([string]$Root) {
    # Lines "<hash>  <path>"; "-" or a bare path: the hash is not known.
    $known = New-Object 'Collections.Generic.Dictionary[string,string]' ([StringComparer]::OrdinalIgnoreCase)
    $list = Join-Path $Root $Manifest
    if (Test-Path -LiteralPath $list) {
        foreach ($line in Get-Content -LiteralPath $list -Encoding UTF8) {
            $hash = '-'
            if ($line -match '^([0-9a-f]{64}|-)  (.+)$') { $hash = $Matches[1]; $line = $Matches[2] }
            if (Test-OwnPath $line) { $known[$line] = $hash }
        }
    }
    return , $known
}

function Clear-ReadOnly([string]$Path) {
    if ([IO.File]::Exists($Path)) { (New-Object IO.FileInfo $Path).IsReadOnly = $false }
}

function Set-File([string]$Source, [string]$Target) {
    # Written beside the target and renamed, so that no file is ever half written.
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $Target))
    try {
        Clear-ReadOnly "$Target.cf-new"
        [IO.File]::Copy($Source, "$Target.cf-new", $true)
        Clear-ReadOnly "$Target.cf-new"
        Clear-ReadOnly $Target
        if ([IO.File]::Exists($Target)) { [IO.File]::Replace("$Target.cf-new", $Target, [NullString]::Value) }
        else { [IO.File]::Move("$Target.cf-new", $Target) }
    } catch {
        try { [IO.File]::Delete("$Target.cf-new") } catch {}
        throw "$Target cannot be written. Close the program that has it open (an editor, a virus scanner), then run update.bat again."
    }
}

function Keep-Change([string]$Root, [string]$Kept, [string]$Relative, $Known) {
    # A file that is not as it was shipped (or nobody knows how that was) is the user's work: keep a copy.
    $target = Join-Path $Root $Relative
    if ($Relative -eq $Manifest -or ($Known.ContainsKey($Relative) -and $Known[$Relative] -eq (Get-ContentHash $target))) { return }
    Set-File $target (Join-Path (Join-Path $Root $Kept) $Relative)
    Say "  Your version of $Relative is kept in $Kept"
}

function Copy-NewVersion([string]$Root, [string]$New, [string]$Backup) {
    $known = Read-Manifest $Root
    $shipped = @(Get-ChildItem -LiteralPath $New -Recurse -File -Force |
        ForEach-Object { $_.FullName.Substring($New.Length + 1).Replace('\', '/') } |
        Where-Object { Test-OwnPath $_ })
    $still = New-Object 'Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    $shipped | ForEach-Object { [void]$still.Add($_) }
    $kept = 'kept-changes\' + (Get-Date -Format 'yyyy-MM-dd_HHmmss')

    # The repair script goes in first: from here on the .bat files can take the update back.
    Set-File (Join-Path $Root 'scripts\restore.ps1') (Join-Path $Backup 'restore.ps1')
    $added = Join-Path $Backup 'added.txt'
    foreach ($relative in $shipped) {
        $source = Join-Path $New $relative
        $target = Join-Path $Root $relative
        if ([IO.File]::Exists($target)) {
            if ((Get-FileSha256 $source) -eq (Get-FileSha256 $target)) { continue }
            Set-File $target (Join-Path (Join-Path $Backup 'files') $relative)
            if ((Get-ContentHash $source) -ne (Get-ContentHash $target)) { Keep-Change $Root $kept $relative $known }
        } else {
            Add-Content -LiteralPath $added -Value $relative -Encoding UTF8
        }
        Set-File $source $target
    }
    foreach ($relative in @($known.Keys)) {
        $target = Join-Path $Root $relative
        if (-not $still.Contains($relative) -and [IO.File]::Exists($target)) {
            Set-File $target (Join-Path (Join-Path $Backup 'files') $relative)
            Keep-Change $Root $kept $relative $known
            try { Clear-ReadOnly $target; [IO.File]::Delete($target) }
            catch { throw "$target cannot be removed. Close the program that has it open, then run update.bat again." }
        }
    }
}

function Restore-Backup([string]$Backup) {
    if (-not (Test-Path -LiteralPath (Join-Path $Backup 'restore.ps1'))) {
        Remove-Item -LiteralPath $Backup -Recurse -Force   # stopped before anything was changed
        return
    }
    $ErrorActionPreference = 'Continue'
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Backup 'restore.ps1') -LockHeld
    if ($LASTEXITCODE -ne 42) { throw "The old version could not be put back; its files are in .tools\backup." }
}

function Update-Packages([string]$Root) {
    if (-not (Test-Path -LiteralPath (Join-Path $Root '.venv'))) {
        Say "Run install.bat to install the packages."
        return
    }
    Say "The needed packages changed; installing them..."
    $ErrorActionPreference = 'Continue'
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\install.ps1') -NonInteractive -SkipGpuCheck -FromUpdate
    if ($LASTEXITCODE -ne 42) { throw "The new packages could not be installed." }
}

function Update-FromGit([string]$Root) {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "This folder was made with git, but git was not found. Update it with your git program." }
    $ErrorActionPreference = 'Continue'
    $changes = & git -C $Root status --porcelain --untracked-files=no
    if ($LASTEXITCODE -ne 0) { throw "git could not read this folder." }
    if ($changes) { throw "Program files were changed here, so nothing was updated. Save or undo the changes first (git status shows them)." }
    $before = Get-RequirementsKey $Root
    & git -C $Root pull --ff-only
    if ($LASTEXITCODE -ne 0) { throw "git pull did not work; the messages above say why. Nothing was changed by force." }
    if ($before -ne (Get-RequirementsKey $Root)) { Update-Packages $Root }
}

function Update-FromArchive([string]$Root) {
    $work = Join-Path $Root '.tools\update'
    $backup = Join-Path $Root '.tools\backup'
    if (Test-Path -LiteralPath $backup) { Restore-Backup $backup }
    if (Test-Path -LiteralPath $work) { Remove-Item -LiteralPath $work -Recurse -Force }
    [void][IO.Directory]::CreateDirectory($work)
    try {
        $current = Get-VersionFrom (Join-Path $Root 'camera_flux\__init__.py')
        Save-Download $VersionUrl (Join-Path $work 'version.txt')
        $latest = Get-VersionFrom (Join-Path $work 'version.txt')
        if ($latest -le $current) {
            Say "You already have the newest version ($current)."
            return
        }
        Say "Downloading version $latest (you have $current)..."
        $zip = Join-Path $work 'new.zip'
        Save-Download $ArchiveUrl $zip
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $unpacked = Join-Path $work 'new'
        [IO.Compression.ZipFile]::ExtractToDirectory($zip, $unpacked)

        $folders = @(Get-ChildItem -LiteralPath $unpacked -Directory -Force)
        if ($folders.Count -ne 1) { throw "The download is not camera-flux; nothing was changed." }
        $new = $folders[0].FullName
        $problem = Get-ArchiveProblem $new
        if ($problem) { throw "The download is not camera-flux ($problem); nothing was changed." }
        if ((Get-VersionFrom (Join-Path $new 'camera_flux\__init__.py')) -le $current) { throw "The download is not newer; nothing was changed." }

        $before = Get-RequirementsKey $Root
        try {
            Copy-NewVersion $Root $new $backup
            if ($before -ne (Get-RequirementsKey $Root)) { Update-Packages $Root }
        } catch {
            Say "The update failed; restoring version $current."
            if (Test-Path -LiteralPath $backup) { Restore-Backup $backup }
            throw "$($_.Exception.Message)`nRun install.bat to repair the packages if camera-flux does not start."
        }
        # From here the new version is whole: restore.ps1 then only clears up, also after a stop.
        Set-Content -LiteralPath (Join-Path $backup 'complete') -Value 'The update was finished.'
        Restore-Backup $backup
        Say "camera-flux is now version $latest."
    } finally {
        Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
    }
}

if ($MyInvocation.InvocationName -eq '.') { return }   # the tests load only the functions
$Root = Split-Path -Parent $PSScriptRoot
if ($WriteManifest) {
    $lines = @(& git -C $Root ls-files) | ForEach-Object {
        $hash = '-'   # the manifest cannot hold its own hash
        if ($_ -ne $Manifest) { $hash = Get-ContentHash (Join-Path $Root $_) }
        "$hash  $_"
    }
    [IO.File]::WriteAllText((Join-Path $Root $Manifest), (($lines -join "`n") + "`n"))
    exit 0
}
try {
    Set-Location -LiteralPath $Root
    $lock = Lock-Program $Root
    if (-not $lock) { throw "camera-flux is running. Close its window, wait for a running job, then run update.bat again." }
    try {
        if (Test-Path -LiteralPath (Join-Path $Root '.git')) { Update-FromGit $Root } else { Update-FromArchive $Root }
    } finally {
        $lock.Dispose()
    }
    exit 42   # not 0, which PowerShell also gives for a script it cannot read
} catch {
    Say "`nSTOPPED: $($_.Exception.Message)"
    exit 1
}
