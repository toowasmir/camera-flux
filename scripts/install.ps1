# Installs camera-flux into its own folder. Started by install.bat.
# Nothing system-wide: no administrator, no registry, no PATH. Outside the folder only uv's Python and cache, and the shortcut.
param(
    [switch]$NonInteractive,      # ask nothing; no shortcut unless -ShortcutDir is given
    [string]$ShortcutDir = '',    # where the shortcut goes (default: the desktop, after asking)
    [switch]$SkipGpuCheck,
    [switch]$FromUpdate           # update.ps1 already holds the program lock
)

. (Join-Path $PSScriptRoot 'common.ps1')

$UvVersion = '0.13.12'
$UvUrl = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
$UvSha256 = '12c4aa5774d2924cbc8b9b7a6b351951f9dfc5d7f11995742ed558434114bd1d'
$PythonVersion = '3.12'
$MinDriver = 580        # first driver branch for CUDA 13
$MinGpuMiB = 7500       # 8 GB cards report a little under 8192

function Get-PathWarnings([string]$Path, [string]$OneDrive = $env:OneDrive) {
    if ($Path -match '[^\x20-\x7E]') { "The folder name has non-English letters. Some libraries cannot open such paths." }
    if ($Path -match ' ') { "The folder name has spaces. This usually works; if something fails, use a folder such as C:\camera-flux." }
    if ($Path.Length -gt 90) { "The folder path is very long ($($Path.Length) letters). Windows may fail to create deep files." }
    if ($Path -match '\\OneDrive' -or ($OneDrive -and $Path.StartsWith($OneDrive, [StringComparison]::OrdinalIgnoreCase))) {
        "The folder is inside OneDrive, which would upload several GB and can lock files. Use a folder outside OneDrive."
    }
    $network = $Path.StartsWith('\\')
    if (-not $network) {
        try { $network = ([IO.DriveInfo]([IO.Path]::GetPathRoot($Path))).DriveType -eq 'Network' } catch {}
    }
    if ($network) { "The folder is on a network drive. Use a folder on this PC." }
}

function Get-GpuProblem([string]$SmiLine) {
    # One line of: nvidia-smi --query-gpu=driver_version,memory.total --format=csv,noheader,nounits
    if ($SmiLine -notmatch '^\s*(\d+)\.\d+\s*,\s*(\d+)\s*$') { return "nvidia-smi gave an answer that was not understood: $SmiLine" }
    $driver = [int]$Matches[1]
    $memory = [int]$Matches[2]
    if ($driver -lt $MinDriver) {
        return "The NVIDIA driver is too old (version $driver, needed $MinDriver or newer). Update it from nvidia.com or with the NVIDIA app."
    }
    if ($memory -lt $MinGpuMiB) {
        return "The graphics card has $memory MiB of memory; camera-flux needs an 8 GB card or larger."
    }
    return ''
}

function Get-FolderGB([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return 0 }
    $sum = (Get-ChildItem -LiteralPath $Path -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
    return [double]$sum / 1GB
}

function Get-NeededGB([double]$VenvGB, [double]$WeightsGB) {
    # About 4 GB of packages and 9 GB of models; what is already there does not count again.
    return [Math]::Round(13 - [Math]::Min($VenvGB, 4) - [Math]::Min($WeightsGB, 9), 1)
}

function Get-VenvState([string]$Venv) {
    if (-not (Test-Path -LiteralPath $Venv)) { return 'none' }
    $python = Join-Path $Venv 'Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) { return 'broken' }
    $ErrorActionPreference = 'Continue'
    try { $version = & $python -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null } catch { return 'broken' }
    if ($version -ne $PythonVersion) { return 'broken' }
    if (Test-Path -LiteralPath (Join-Path $Venv 'camera-flux.installing')) { return 'interrupted' }
    return 'ok'
}

function Invoke-Checked([string]$What, [string]$Program, [string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'   # progress on stderr is not an error
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE). The messages above say why. Run install.bat again to continue." }
}

function Test-Uv([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    try { return [bool]((& $Path --version) -match "^uv $([regex]::Escape($UvVersion))\b") } catch { return $false }
}

function Install-Uv([string]$Root) {
    $tools = Join-Path $Root '.tools'
    $uv = Join-Path $tools 'uv.exe'
    if (Test-Uv $uv) { return $uv }
    [void][IO.Directory]::CreateDirectory($tools)
    $zip = Join-Path $tools 'uv.zip'
    Save-Download $UvUrl $zip
    if ((Get-FileSha256 $zip) -ne $UvSha256) {
        Remove-Item -LiteralPath $zip -Force
        throw "The downloaded uv does not match its checksum, so it was deleted and not run. Try again later."
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $new = Join-Path $tools 'uv-new.exe'   # renamed when it has run: a half-written uv.exe is never left
    $archive = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        $entry = $archive.Entries | Where-Object { $_.Name -eq 'uv.exe' } | Select-Object -First 1
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $new, $true)
    } finally {
        $archive.Dispose()
    }
    Remove-Item -LiteralPath $zip -Force
    if (-not (Test-Uv $new)) { throw "The downloaded uv does not run on this PC. An antivirus program may have stopped it." }
    Move-Item -LiteralPath $new -Destination $uv -Force
    return $uv
}

function New-Shortcut([string]$Root, [string]$Folder) {
    [void][IO.Directory]::CreateDirectory($Folder)
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $Folder 'camera-flux.lnk'))
    $link.TargetPath = Join-Path $Root 'camera-flux.bat'
    $link.WorkingDirectory = $Root
    $link.IconLocation = (Join-Path $Root 'assets\icon.ico') + ',0'
    $link.WindowStyle = 7   # minimised: the .bat only starts the window
    $link.Description = 'camera-flux'
    $link.Save()
}

function Install-CameraFlux([string]$Root) {
    # Held to the end, so that neither the program nor an update starts in between.
    $lock = $null
    if (-not $FromUpdate) {
        $lock = Lock-Program $Root
        if (-not $lock) { throw "camera-flux or an update is running. Close its window, wait for it, then run install.bat again." }
    }
    try { Install-Steps $Root } finally { if ($lock) { $lock.Dispose() } }
}

function Install-Steps([string]$Root) {
    Set-Location -LiteralPath $Root
    Say "camera-flux installer. Folder: $Root"

    Say "`n[1/7] Checking Windows..."
    if (-not [Environment]::Is64BitOperatingSystem -or [Environment]::OSVersion.Version.Major -lt 10) {
        throw "camera-flux needs 64-bit Windows 10 or 11."
    }
    if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -or $env:PROCESSOR_ARCHITEW6432 -eq 'ARM64') {
        throw "camera-flux does not work on ARM processors."
    }
    Get-PathWarnings $Root | ForEach-Object { Say "  WARNING: $_" }

    Say "[2/7] Checking the NVIDIA graphics card and driver..."
    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if (-not $smi) { throw "No NVIDIA driver was found (nvidia-smi is missing). camera-flux needs an NVIDIA graphics card with a current driver." }
    $ErrorActionPreference = 'Continue'
    $line = & $smi.Source --query-gpu=driver_version,memory.total --format=csv,noheader,nounits | Select-Object -First 1
    $ErrorActionPreference = 'Stop'
    $problem = Get-GpuProblem "$line"
    if ($problem) { throw $problem }

    Say "[3/7] Checking free disk space..."
    $venv = Join-Path $Root '.venv'
    $needed = Get-NeededGB (Get-FolderGB $venv) (Get-FolderGB (Join-Path $Root 'weights'))
    $drive = $null
    try { $drive = [IO.DriveInfo]([IO.Path]::GetPathRoot($Root)) } catch {}
    if ($drive) {
        $free = [Math]::Round($drive.AvailableFreeSpace / 1GB, 1)
        if ($free -lt $needed) { throw "Not enough disk space: $free GB free on $($drive.Name), about $needed GB needed. Free some space and run install.bat again." }
    } else {
        Say "  WARNING: free space could not be checked; about $needed GB is needed."
    }

    Say "[4/7] Getting uv $UvVersion (the package installer)..."
    $uv = Install-Uv $Root
    $env:UV_NO_CONFIG = '1'   # settings of the user's own uv must not change what is installed

    Say "[5/7] Preparing Python $PythonVersion in .venv..."
    $state = Get-VenvState $venv
    if ($state -eq 'broken') {
        if ((Get-Item -LiteralPath $venv -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw ".venv is a link to another folder and does not work. Remove the link yourself, then run install.bat again."
        }
        Say "  The old .venv is incomplete; making it again."
        Remove-Item -LiteralPath $venv -Recurse -Force
        $state = 'none'
    }
    if ($state -eq 'none') {
        Invoke-Checked 'Downloading Python' $uv @('python', 'install', $PythonVersion, '--no-bin', '--no-registry')
        Invoke-Checked 'Creating .venv' $uv @('venv', '--python', $PythonVersion, '--python-preference', 'only-managed', '.venv')
    }
    $python = Join-Path $venv 'Scripts\python.exe'

    Say "[6/7] Installing the packages (several GB the first time; this takes a while)..."
    $packages = @('pip', 'install', '--python', $python, '--index-strategy', 'unsafe-best-match')
    foreach ($name in 'torch', 'base', 'pose', 'matte', 'window') { $packages += @('-r', "requirements/$name.txt") }
    if ($state -eq 'interrupted') {
        Say "  The last installation was stopped; installing every package again."
        $packages += '--reinstall'
    }
    $marker = Join-Path $venv 'camera-flux.installing'
    Set-Content -LiteralPath $marker -Value 'An installation is running or was stopped.'
    Invoke-Checked 'Installing the packages' $uv $packages
    Invoke-Checked 'Loading the installed packages' $python @('-c', 'import torch, torchvision, cv2, onnxruntime, transformers, gem, soma, webview, camera_flux.ui')
    Remove-Item -LiteralPath $marker -Force

    Say "[7/7] Testing the graphics card..."
    if ($SkipGpuCheck) {
        Say "  Skipped."
    } else {
        Invoke-Checked 'The graphics card test' $python @('scripts\check_env.py')
    }

    Say "`ncamera-flux is installed. Start it with camera-flux.bat."
    Say "The AI models (about 9 GB) are downloaded at the first start, after you accept their licences."

    $folder = $ShortcutDir
    if (-not $folder -and -not $NonInteractive) {
        if ((Read-Host "Put a camera-flux shortcut on the desktop? [Y/n]") -notmatch '^\s*[nN]') {
            $folder = [Environment]::GetFolderPath('Desktop')
        }
    }
    if ($folder) {
        try {
            New-Shortcut $Root $folder
            Say "Shortcut made in $folder"
        } catch {
            Say "The shortcut could not be made ($($_.Exception.Message)). Start camera-flux.bat directly."
        }
    }
}

if ($MyInvocation.InvocationName -eq '.') { return }   # the tests load only the functions
try {
    Install-CameraFlux (Split-Path -Parent $PSScriptRoot)
    exit 42   # not 0, which PowerShell also gives for a script it cannot read
} catch {
    Say "`nSTOPPED: $($_.Exception.Message)"
    exit 1
}
