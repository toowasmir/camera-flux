# Takes back an update that did not finish. ASCII only, and it needs no other file: the updater puts a copy
# of it into .tools\backup\ before it changes anything, and the .bat files start that copy.
# Exit code 42: done (not 0, which PowerShell also gives for a script it cannot read).
param([switch]$LockHeld)   # update.ps1 already holds the program lock

$ErrorActionPreference = 'Stop'
$backup = $PSScriptRoot
$root = Split-Path -Parent (Split-Path -Parent $backup)

function Test-Inside([string]$Relative) {
    return $Relative -and $Relative -notmatch '^[/\\]|:|(^|[/\\])\.\.([/\\]|$)'
}

function Clear-ReadOnly([string]$Path) {
    if ([IO.File]::Exists($Path)) { (New-Object IO.FileInfo $Path).IsReadOnly = $false }
}

function Test-Same([string]$First, [string]$Second) {
    try {
        $sha = [Security.Cryptography.SHA256]::Create()
        $one, $two = foreach ($path in $First, $Second) { [BitConverter]::ToString($sha.ComputeHash([IO.File]::ReadAllBytes($path))) }
        return $one -eq $two
    } catch {
        return $false
    }
}

try {
    if ((Split-Path -Leaf $backup) -ne 'backup') { throw 'This script only runs from .tools\backup.' }
    $lock = $null
    if (-not $LockHeld) {
        [void][IO.Directory]::CreateDirectory("$root\output")
        $lock = [IO.File]::Open("$root\output\.ui.guard", 'OpenOrCreate', 'ReadWrite', 'ReadWrite')
        try { $lock.Lock(0, 1) } catch { throw 'camera-flux or an update is running. Wait for it, then try again.' }
    }
    $stuck = @()
    # "complete": the update had written everything; only clearing up was left.
    if (-not (Test-Path -LiteralPath "$backup\complete")) {
        Write-Host 'The last update did not finish; putting the old version back...'
        if (Test-Path -LiteralPath "$backup\added.txt") {
            foreach ($relative in Get-Content -LiteralPath "$backup\added.txt" -Encoding UTF8) {
                if (-not (Test-Inside $relative)) { continue }
                foreach ($path in "$root\$relative", "$root\$relative.cf-new") {
                    # A new file that stays behind does the old version no harm.
                    try { if ([IO.File]::Exists($path)) { Clear-ReadOnly $path; [IO.File]::Delete($path) } }
                    catch { Write-Host "  $path could not be removed; you can delete it later." }
                }
            }
        }
        if (Test-Path -LiteralPath "$backup\files") {
            foreach ($file in Get-ChildItem -LiteralPath "$backup\files" -Recurse -File -Force) {
                if ($file.Name -like '*.cf-new') { continue }   # a copy that was never finished
                $target = $root + $file.FullName.Substring("$backup\files".Length)
                if (Test-Same $file.FullName $target) { continue }
                try {
                    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $target))
                    Clear-ReadOnly "$target.cf-new"
                    [IO.File]::Copy($file.FullName, "$target.cf-new", $true)
                    Clear-ReadOnly "$target.cf-new"
                    Clear-ReadOnly $target
                    if ([IO.File]::Exists($target)) { [IO.File]::Replace("$target.cf-new", $target, [NullString]::Value) }
                    else { [IO.File]::Move("$target.cf-new", $target) }
                } catch {
                    try { [IO.File]::Delete("$target.cf-new") } catch {}
                    $stuck += $target
                }
            }
        }
    }
    if ($stuck) {
        throw "These files cannot be written:`n  $($stuck -join "`n  ")`nClose the program that has them open (an editor, a virus scanner), or restart the PC, then start this again."
    }
    # Renamed first: a stop while deleting must not leave half a backup that looks like a whole one.
    $done = "$root\.tools\backup-done"
    try {
        if (Test-Path -LiteralPath $done) { Remove-Item -LiteralPath $done -Recurse -Force }
        [IO.Directory]::Move($backup, $done)
        Remove-Item -LiteralPath $done -Recurse -Force -ErrorAction SilentlyContinue
    } catch {
        [IO.File]::Delete("$backup\restore.ps1")   # without it the backup counts as finished with
    }
    if ($lock) { $lock.Dispose() }
    exit 42
} catch {
    Write-Host "STOPPED: $($_.Exception.Message)"
    exit 1
}
