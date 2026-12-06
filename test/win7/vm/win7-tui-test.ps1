<#
SPDX-License-Identifier: MIT

Win7 interactive TUI test harness for PiG.

Runs the Win7 pig binary inside ConEmu in the guest, captures ConEmu's ANSI
console log, renders it with pyte on the host, and asserts the screen text.
ConEmu supplies the VT rendering that Windows 7 conhost lacks.

The guest needs VMware Tools, the pigtest admin account, ConEmu, and the Win7
pig binary. The script installs ConEmu from conemu-win7.7z when missing and
copies the binary on each run unless -SkipExeCopy is set.

Run:
    powershell -NoProfile -ExecutionPolicy Bypass -File .\win7-tui-test.ps1

The scenario file names each step's SendKeys string and expected screen text.
A step marked knownFailure that fails is reported as SKIP; when the product is
fixed it becomes PASS and the marker can be removed.
#>

[CmdletBinding()]
param(
    [string]$Exe = '',
    [string]$Scenario = '',
    [string]$Vmrun = 'C:\Program Files (x86)\VMware\VMware Workstation\vmrun.exe',
    [string]$Vmx = 'C:\Users\s0rry\Documents\Virtual Machines\Windows_7_x64\Windows_7_x64.vmx',
    [string]$GuestUser = $env:WIN7_USER,
    [string]$GuestPass = $env:WIN7_PASS,
    [string]$GuestDir = 'C:\Users\Public\pigtest',
    [string]$OutRoot = '',
    [int]$StepTimeoutSeconds = 15,
    [switch]$SkipExeCopy,
    [switch]$DryRun,
    [switch]$ValidateOnly
)

$ErrorActionPreference = 'Stop'

if (-not $Exe) { $Exe = Join-Path $PSScriptRoot '..\..\..\pig-win7-amd64.exe' }
if (-not $Scenario) { $Scenario = Join-Path $PSScriptRoot 'win7-tui-tests.json' }
if (-not $OutRoot) { $OutRoot = Join-Path $PSScriptRoot 'runs' }

$configPath = Join-Path $PSScriptRoot 'config.local.ps1'
if (Test-Path $configPath) { . $configPath }
if (-not $GuestUser) { $GuestUser = $env:WIN7_USER }
if (-not $GuestPass) { $GuestPass = $env:WIN7_PASS }

function Stop-WithError {
    param([string]$Message)
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 2
}

function Test-VmRunning {
    $lines = & $Vmrun -T ws list 2>&1
    $vmxFull = [IO.Path]::GetFullPath($Vmx)
    foreach ($line in $lines) {
        $text = "$line".Trim()
        if ($text -match '\.vmx$') {
            try {
                if ([IO.Path]::GetFullPath($text) -ieq $vmxFull) { return $true }
            } catch { }
        }
    }
    return $false
}

function Wait-VmTools {
    $deadline = (Get-Date).AddMinutes(3)
    $state = ''
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 3
        $state = (& $Vmrun -T ws checkToolsState $Vmx 2>&1) -join ''
        if ($state -eq 'installed' -or $state -eq 'running') { return }
    }
    throw "VMware Tools is not ready: $state"
}

function Invoke-Vm {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$VmrunArgs)
    $out = & $Vmrun -T ws @VmrunArgs 2>&1
    if ($LASTEXITCODE -ne 0) { throw "vmrun failed ($LASTEXITCODE): $($out -join ' ')" }
    return $out
}

function Invoke-Guest {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$VmrunArgs)
    $out = & $Vmrun -T ws -gu $GuestUser -gp $GuestPass @VmrunArgs 2>&1
    if ($LASTEXITCODE -ne 0) { throw "vmrun failed ($LASTEXITCODE): $($out -join ' ')" }
    return $out
}

function Test-GuestFile {
    param([string]$Path)
    $null = & $Vmrun -T ws -gu $GuestUser -gp $GuestPass fileExistsInGuest $Vmx $Path 2>&1
    return ($LASTEXITCODE -eq 0)
}

function Test-GuestDir {
    param([string]$Path)
    $null = & $Vmrun -T ws -gu $GuestUser -gp $GuestPass directoryExistsInGuest $Vmx $Path 2>&1
    return ($LASTEXITCODE -eq 0)
}

# Static checks. ConEmu host files are only required when the guest lacks it.
foreach ($check in @(
    @{ Path = $Vmrun; Label = 'vmrun' },
    @{ Path = $Vmx; Label = 'VMX' },
    @{ Path = $Exe; Label = 'Win7 executable' },
    @{ Path = $Scenario; Label = 'TUI scenario' },
    @{ Path = (Join-Path $PSScriptRoot 'parse_tui.py'); Label = 'parse_tui.py' },
    @{ Path = (Join-Path $PSScriptRoot 'check_tui.py'); Label = 'check_tui.py' },
    @{ Path = (Join-Path $PSScriptRoot 'vendor\pyte'); Label = 'vendored pyte' }
)) {
    if (-not (Test-Path $check.Path)) { Stop-WithError "Cannot find $($check.Label): $($check.Path)" }
}
$Vmrun = (Resolve-Path $Vmrun).Path
$Vmx = (Resolve-Path $Vmx).Path
$Exe = (Resolve-Path $Exe).Path
$Scenario = (Resolve-Path $Scenario).Path

try {
    $scenarioData = Get-Content -Raw $Scenario | ConvertFrom-Json
} catch {
    Stop-WithError "Cannot parse TUI scenario: $($_.Exception.Message)"
}
$cols = if ($scenarioData.cols) { [int]$scenarioData.cols } else { 80 }
$rows = if ($scenarioData.rows) { [int]$scenarioData.rows } else { 25 }
$startupWaitMs = if ($scenarioData.startupWaitMs) { [int]$scenarioData.startupWaitMs } else { 8000 }
$steps = @($scenarioData.steps)
if ($steps.Count -eq 0) { Stop-WithError "TUI scenario has no steps: $Scenario" }
foreach ($step in $steps) {
    if (-not $step.name) { Stop-WithError "Every TUI step needs a name" }
}

if ($ValidateOnly) {
    Write-Host "vmrun:    $Vmrun"
    Write-Host "vmx:      $Vmx"
    Write-Host "exe:      $Exe"
    Write-Host "scenario: $Scenario ($($steps.Count) steps, ${cols}x${rows})"
    if ($GuestUser -and $GuestPass) {
        Write-Host "guest credentials: set"
        $running = Test-VmRunning
        Write-Host "VM running: $running"
        if ($running) {
            Write-Host "guest ConEmu: $(Test-GuestFile "$GuestDir\conemu\ConEmu64.exe")"
            Write-Host "guest pig:    $(Test-GuestFile "$GuestDir\pig-win7-amd64.exe")"
        }
    } else {
        Write-Host "guest credentials: missing" -ForegroundColor Yellow
    }
    exit 0
}

if ($DryRun) {
    Write-Host "DryRun: $Scenario"
    Write-Host "  ${cols}x${rows}, startup ${startupWaitMs}ms"
    foreach ($step in $steps) {
        $keys = if ($step.keys) { " keys=$($step.keys)" } else { '' }
        $known = if ($step.knownFailure) { ' knownFailure' } else { '' }
        Write-Host "  - $($step.name)$keys$known"
    }
    exit 0
}

if (-not $GuestUser) { Stop-WithError "WIN7_USER is not set. Set it in the environment or config.local.ps1" }
if (-not $GuestPass) { Stop-WithError "WIN7_PASS is not set. Set it in the environment or config.local.ps1" }

if (Test-VmRunning) {
    Write-Host "Reusing the running VM"
} else {
    Invoke-Vm start $Vmx nogui | Out-Null
    Write-Host "Started the VM"
}
try {
    Wait-VmTools
} catch {
    Stop-WithError $_.Exception.Message
}
Write-Host "VMware Tools is ready"

# Ensure ConEmu in the guest.
if (-not (Test-GuestFile "$GuestDir\conemu\ConEmu64.exe")) {
    Write-Host "Installing ConEmu in the guest"
    $setupArchive = Join-Path $PSScriptRoot 'conemu\conemu-win7.7z'
    $setupScript = Join-Path $PSScriptRoot 'setup-conemu.cmd'
    $setupXml = Join-Path $PSScriptRoot 'conemu\ConEmu.xml'
    $sevenZip = 'C:\Program Files (x86)\VMware\VMware Workstation\7za.exe'
    foreach ($path in @($setupArchive, $setupScript, $setupXml, $sevenZip)) {
        if (-not (Test-Path $path)) { Stop-WithError "Cannot find ConEmu setup file: $path" }
    }
    Invoke-Guest CopyFileFromHostToGuest $Vmx $setupArchive "$GuestDir\conemu-win7.7z" | Out-Null
    Invoke-Guest CopyFileFromHostToGuest $Vmx $setupScript "$GuestDir\setup-conemu.cmd" | Out-Null
    Invoke-Guest CopyFileFromHostToGuest $Vmx $sevenZip "$GuestDir\7za.exe" | Out-Null
    Invoke-Guest runProgramInGuest $Vmx 'C:\Windows\System32\cmd.exe' /c "$GuestDir\setup-conemu.cmd" | Out-Null
    Invoke-Guest CopyFileFromHostToGuest $Vmx $setupXml "$GuestDir\conemu\ConEmu.xml" | Out-Null
    if (-not (Test-GuestFile "$GuestDir\conemu\ConEmu64.exe")) { Stop-WithError "ConEmu installation failed" }
    Write-Host "ConEmu installed"
}

foreach ($name in @('run-tui-test.cmd', 'sendkeys-tui.vbs', 'sendkeys-tui.cmd')) {
    $hostPath = Join-Path $PSScriptRoot $name
    if (-not (Test-Path $hostPath)) { Stop-WithError "Cannot find $hostPath" }
    Invoke-Guest CopyFileFromHostToGuest $Vmx $hostPath "$GuestDir\$name" | Out-Null
}

if ($SkipExeCopy) {
    if (-not (Test-GuestFile "$GuestDir\pig-win7-amd64.exe")) {
        Stop-WithError "Guest pig binary is missing and -SkipExeCopy was set"
    }
} else {
    Write-Host "Copying the Win7 executable to the guest"
    Invoke-Guest CopyFileFromHostToGuest $Vmx $Exe "$GuestDir\pig-win7-amd64.exe" | Out-Null
}

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$runDir = Join-Path $OutRoot "$stamp-tui"
New-Item -ItemType Directory -Force $runDir | Out-Null
Copy-Item $Scenario (Join-Path $runDir 'scenario.json') -Force
$logName = "tui-$stamp"
$guestLogDir = "$GuestDir\conemu-logs\$logName"
$exeHash = (Get-FileHash $Exe -Algorithm SHA256).Hash
$runStart = Get-Date
$harnessError = $null
$results = @()
$passCount = 0
$failCount = 0
$skipCount = 0

try {
    Write-Host "Starting the TUI in ConEmu"
    Invoke-Guest runProgramInGuest $Vmx -noWait 'C:\Windows\System32\cmd.exe' /c "$GuestDir\run-tui-test.cmd" $logName | Out-Null
    Start-Sleep -Milliseconds $startupWaitMs

    foreach ($step in $steps) {
        $name = [string]$step.name
        $stepStart = Get-Date
        if ($step.keys) {
            $keysPath = Join-Path $runDir "$name.keys.txt"
            [IO.File]::WriteAllText($keysPath, [string]$step.keys, (New-Object System.Text.UTF8Encoding($false)))
            Invoke-Guest CopyFileFromHostToGuest $Vmx $keysPath "$GuestDir\tui-keys.txt" | Out-Null
            Invoke-Guest runProgramInGuest $Vmx 'C:\Windows\System32\cmd.exe' /c "$GuestDir\sendkeys-tui.cmd" | Out-Null
            try {
                Invoke-Guest CopyFileFromGuestToHost $Vmx "$GuestDir\tui-sendkeys-result.txt" (Join-Path $runDir "$name.sendkeys.txt") | Out-Null
            } catch { }
        }
        $waitMs = if ($step.waitMs) { [int]$step.waitMs } else { 1500 }
        Start-Sleep -Milliseconds $waitMs

        $timeout = if ($step.timeoutSeconds) { [int]$step.timeoutSeconds } else { $StepTimeoutSeconds }
        $deadline = (Get-Date).AddSeconds($timeout)
        $passed = $false
        $lastResult = $null
        $lastLog = $null
        $specPath = Join-Path $runDir "$name.spec.txt"
        $specLines = @()
        foreach ($item in @($step.expect)) { if ($item) { $specLines += "+$item" } }
        foreach ($item in @($step.expectNotContains)) { if ($item) { $specLines += "-$item" } }
        [IO.File]::WriteAllLines($specPath, $specLines, (New-Object System.Text.UTF8Encoding($false)))

        while ((Get-Date) -lt $deadline) {
            try {
                $listing = Invoke-Guest listDirectoryInGuest $Vmx $guestLogDir
                $guestLog = $listing | ForEach-Object { "$_".Trim() } | Where-Object { $_ -match '\.log$' } | Select-Object -First 1
                if ($guestLog) {
                    $logPath = Join-Path $runDir "$name.log"
                    Invoke-Guest CopyFileFromGuestToHost $Vmx "$guestLogDir\$guestLog" $logPath | Out-Null
                    $lastLog = $logPath
                    $pythonErr = Join-Path $runDir "$name.python.err"
                    $pythonOut = & python (Join-Path $PSScriptRoot 'check_tui.py') $logPath $cols $rows $specPath 2>$pythonErr
                    if ($pythonOut) {
                        try { $lastResult = ($pythonOut -join "`n") | ConvertFrom-Json } catch { $lastResult = $null }
                    }
                    if ($lastResult -and $lastResult.ok) { $passed = $true; break }
                }
            } catch { }
            Start-Sleep -Milliseconds 1000
        }

        $known = [bool]$step.knownFailure
        if ($passed) {
            $status = if ($known) { 'PASS (known failure fixed)' } else { 'PASS' }
            $passCount++
        } elseif ($known) {
            $status = 'SKIP (known Win7 limitation)'
            $skipCount++
        } else {
            $status = 'FAIL'
            $failCount++
        }
        $message = ''
        if ($lastResult) {
            if ($lastResult.missing) { $message = 'missing: ' + (@($lastResult.missing) -join ' | ') }
            if ($lastResult.forbidden) {
                $forbidden = 'forbidden: ' + (@($lastResult.forbidden) -join ' | ')
                if ($message) { $message += '; ' } else { $message = '' }
                $message += $forbidden
            }
        } elseif (-not $passed) {
            $message = 'no result before timeout'
        }
        $results += [pscustomobject]@{
            name = $name
            status = $status
            ok = $passed
            message = $message
            keys = [string]$step.keys
            log = $lastLog
            screen = if ($lastResult) { $lastResult.screen } else { $null }
            seconds = [Math]::Round(((Get-Date) - $stepStart).TotalSeconds, 2)
        }
        $color = if ($status -like 'PASS*') { 'Green' } elseif ($status -like 'SKIP*') { 'Yellow' } else { 'Red' }
        Write-Host ("{0} {1} {2}" -f $status, $name, $message) -ForegroundColor $color
    }
} catch {
    $harnessError = $_.Exception.Message
} finally {
    try {
        $procs = Invoke-Guest listProcessesInGuest $Vmx
        foreach ($line in $procs) {
            if ("$line" -match 'pid=(?<pid>\d+).*(ConEmu|pig-win7)') {
                try { Invoke-Guest killProcessInGuest $Vmx ([int]$Matches.pid) | Out-Null } catch { }
            }
        }
        Start-Sleep -Seconds 1
    } catch { }
    try {
        $listing = Invoke-Guest listDirectoryInGuest $Vmx $guestLogDir
        foreach ($line in $listing) {
            $n = "$line".Trim()
            if ($n -and $n -notmatch '^(\.|\.\.)$' -and $n -notmatch '^(Directory list|Total)') {
                try { Invoke-Guest deleteFileInGuest $Vmx "$guestLogDir\$n" | Out-Null } catch { }
            }
        }
        try { Invoke-Guest deleteDirectoryInGuest $Vmx $guestLogDir | Out-Null } catch { }
    } catch { }
}

if ($harnessError) {
    Write-Host "ERROR: $harnessError" -ForegroundColor Red
    exit 2
}

$finishedAt = Get-Date
$report = [ordered]@{
    startedAt = $runStart.ToString('o')
    finishedAt = $finishedAt.ToString('o')
    exe = $Exe
    exeSha256 = $exeHash
    scenario = $Scenario
    cols = $cols
    rows = $rows
    passed = $passCount
    failed = $failCount
    skipped = $skipCount
    steps = $results
    runDir = $runDir
}
$json = $report | ConvertTo-Json -Depth 6
[IO.File]::WriteAllText((Join-Path $runDir 'report.json'), $json, (New-Object System.Text.UTF8Encoding($false)))

Write-Host ''
Write-Host ("Summary: {0} passed, {1} failed, {2} skipped" -f $passCount, $failCount, $skipCount)
Write-Host "Results: $runDir"
if ($failCount -gt 0) { exit 1 }
exit 0
