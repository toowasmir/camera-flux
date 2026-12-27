# Used by install.ps1 and update.ps1. Windows PowerShell 5.1; ASCII only.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # the progress bar makes downloads very slow

function Say([string]$Text) { Write-Host $Text }

function Get-FileSha256([string]$Path) {
    # .NET instead of Get-FileHash: that module can be missing when started from PowerShell 7.
    $stream = [IO.File]::OpenRead($Path)
    try {
        $hash = [Security.Cryptography.SHA256]::Create().ComputeHash($stream)
    } finally {
        $stream.Dispose()
    }
    return ([BitConverter]::ToString($hash) -replace '-', '').ToLower()
}

function Get-ContentHash([string]$Path) {
    # Line ends do not count: a git checkout and the zip of GitHub differ in them.
    $bytes = [byte[]]([IO.File]::ReadAllBytes($Path) -ne 13)
    $hash = [Security.Cryptography.SHA256]::Create().ComputeHash($bytes)
    return ([BitConverter]::ToString($hash) -replace '-', '').ToLower()
}

function Save-Download([string]$Url, [string]$Path) {
    if ($Url -notmatch '^(https://|http://127\.0\.0\.1[:/])') { throw "Refusing to download over an unsafe address: $Url" }
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    try {
        # Not Invoke-WebRequest -OutFile: it reads [ ] in a folder name as a pattern.
        $client = New-Object Net.WebClient
        $client.Headers['User-Agent'] = 'camera-flux'
        $client.DownloadFile($Url, $Path)
    } catch {
        throw "Download failed: $Url`n  $($_.Exception.Message)`n  Check the internet connection and try again."
    }
}

function Get-RequirementsKey([string]$Root) {
    $files = Get-ChildItem -LiteralPath (Join-Path $Root 'requirements') -Filter '*.txt' | Sort-Object Name
    # Line ends do not count.
    return ($files | ForEach-Object { $_.Name + ':' + ((Get-Content -LiteralPath $_.FullName) -join '|') }) -join ';'
}

function Lock-Program([string]$Root) {
    # The same lock as camera_flux/ui/_system.py: the first byte of output\.ui.guard.
    # Returns the open file (keep it, then close it), or $null while camera-flux runs.
    $output = Join-Path $Root 'output'
    [void][IO.Directory]::CreateDirectory($output)
    $file = [IO.File]::Open((Join-Path $output '.ui.guard'), 'OpenOrCreate', 'ReadWrite', 'ReadWrite')
    try {
        $file.Lock(0, 1)
    } catch {
        $file.Dispose()
        return $null
    }
    return $file
}
