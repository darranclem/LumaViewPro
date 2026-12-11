# Make LumaViewPro usable by every Windows account on this PC. Run once, as the
# account that owns the program folder (no administrator rights needed for the
# first three steps):
#
#   powershell -ExecutionPolicy Bypass -File tools\setup_all_users.ps1
#
# 1. The Python the environment (.venv) is built on is usually installed in one
#    user's own profile, where no other account can read it. It is copied to
#    <program folder>\runtime\python313 and .venv is pointed at the copy
#    (pyvenv.cfg; the old one is kept as pyvenv.cfg.bak).
# 2. Every account may write to the shared folders of the microscope: logs and
#    data\layouts. Settings stay per account (%APPDATA%\LumaViewPro). The
#    general shading references (data\shading, one folder per lens) stay
#    writable by the owner only: other accounts keep their own sets in
#    %APPDATA%\LumaViewPro\shading.
# 3. A shortcut "LumaViewPro Navigator" to LumaViewPro.bat is put on the desktop
#    of all users when that is allowed, else in the program folder.
#
# Safe to run again: each step is skipped when it is already done.
$ErrorActionPreference = "Stop"
$App = Split-Path $PSScriptRoot -Parent
$Venv = Join-Path $App ".venv"
$Cfg = Join-Path $Venv "pyvenv.cfg"
if (-not (Test-Path $Cfg)) { throw "No Python environment at $Venv (see CLAUDE.md, Environment)." }

# ---- 1. a Python every account can read
$home_line = (Get-Content $Cfg | Where-Object { $_ -match '^\s*home\s*=' } | Select-Object -First 1)
$PyHome = ($home_line -split '=', 2)[1].Trim()
$Runtime = Join-Path $App "runtime\python313"
if ($PyHome -ieq $Runtime) {
    Write-Host "[1/3] .venv already uses the Python in $Runtime"
} else {
    if (-not (Test-Path (Join-Path $PyHome "python.exe"))) { throw "The Python of .venv is not at $PyHome." }
    Write-Host "[1/3] Copying Python from $PyHome to $Runtime ..."
    New-Item -ItemType Directory -Force $Runtime | Out-Null
    # (Not its own installed packages, tests or manual: .venv has the packages.)
    robocopy $PyHome $Runtime /E /NFL /NDL /NJH /NJS /NP /XD "__pycache__" "site-packages" "test" "Doc" | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "Copying Python failed (robocopy $LASTEXITCODE)." }
    New-Item -ItemType Directory -Force (Join-Path $Runtime "Lib\site-packages") | Out-Null
    if (-not (Test-Path (Join-Path $Runtime "python.exe"))) { throw "The copy has no python.exe." }
    Copy-Item $Cfg "$Cfg.bak" -Force
    $new = Get-Content $Cfg | ForEach-Object {
        if ($_ -match '^\s*home\s*=') { "home = $Runtime" }
        elseif ($_ -match '^\s*executable\s*=') { "executable = $Runtime\python.exe" }
        else { $_ }
    }
    Set-Content -Path $Cfg -Value $new -Encoding ASCII
    & (Join-Path $Venv "Scripts\python.exe") -c "import sys, kivy, numpy, cv2; print('      .venv runs on', sys.base_prefix)"
    if ($LASTEXITCODE -ne 0) {
        Copy-Item "$Cfg.bak" $Cfg -Force
        throw "The environment did not start on the copy; pyvenv.cfg was put back."
    }
}

# ---- 2. shared folders every account may write to
Write-Host "[2/3] Shared folders (logs, layouts): writable by all users"
foreach ($rel in @("logs", "data\layouts")) {
    $dir = Join-Path $App $rel
    New-Item -ItemType Directory -Force $dir | Out-Null
    # S-1-5-32-545 = the local Users group, whatever the language of Windows.
    icacls $dir /grant "*S-1-5-32-545:(OI)(CI)M" /T /C /Q | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Warning "Could not open $dir to all users (icacls $LASTEXITCODE)." }
}

# (An earlier version of this script opened data\shading as well: taken back.)
$shading = Join-Path $App "data\shading"
if (Test-Path $shading) { icacls $shading /remove:g "*S-1-5-32-545" /T /C /Q | Out-Null }

# ---- 3. a shortcut for everyone
$Target = Join-Path $App "LumaViewPro.bat"
$Name = "LumaViewPro Navigator.lnk"
$shell = New-Object -ComObject WScript.Shell
function New-Lnk($path) {
    $s = $shell.CreateShortcut($path)
    $s.TargetPath = $Target
    $s.WorkingDirectory = $App
    $s.WindowStyle = 7          # the text window starts minimised
    $s.Description = "LumaViewPro Navigator (microscope control)"
    $s.IconLocation = (Join-Path $Venv "Scripts\python.exe") + ",0"
    $s.Save()
}
$public = Join-Path ([Environment]::GetFolderPath("CommonDesktopDirectory")) $Name
try {
    New-Lnk $public
    Write-Host "[3/3] Shortcut for all users: $public"
} catch {
    $local = Join-Path $App $Name
    New-Lnk $local
    Write-Host "[3/3] The desktop of all users needs an administrator. The shortcut is here instead:"
    Write-Host "      $local"
    Write-Host "      An administrator can copy it to $(Split-Path $public -Parent); any user can copy it to their own desktop."
}
Write-Host "Done. Other accounts start LumaViewPro with the shortcut or with $Target"
