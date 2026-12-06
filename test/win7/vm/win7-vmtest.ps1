<#
SPDX-License-Identifier: MIT

Win7 VM test harness for PiG.

Runs a Windows executable inside a VMware Workstation Windows 7 guest, captures
each test's exit code and output, and writes a JSON report on the host. The
agent stays on the host. The guest only needs VMware Tools and one local admin
account. No Node.js, no Claude Code, and no PiG installation in the guest.

The harness never creates, reverts, or deletes snapshots. It starts the VM when
it is powered off and leaves it running after the run. Power state and snapshots
stay under manual control.

One-time guest setup, in an elevated cmd inside Win7:
    net user pigtest <password> /add
    net localgroup administrators pigtest /add
    net user pigtest /expires:never

One-time host setup:
    Copy config.local.ps1.example to config.local.ps1 and set WIN7_USER/WIN7_PASS.

Run after each build:
    powershell -NoProfile -ExecutionPolicy Bypass -File .\win7-vmtest.ps1 -Exe ..\bin\pig.exe
#>

[CmdletBinding()]
param(
    [string]$Exe = '',
    [string]$Manifest = '',
    [string]$Vmrun = 'C:\Program Files (x86)\VMware\VMware Workstation\vmrun.exe',
    [string]$Vmx = 'C:\Users\s0rry\Documents\Virtual Machines\Windows_7_x64\Windows_7_x64.vmx',
    [string]$GuestUser = $env:WIN7_USER,
    [string]$GuestPass = $env:WIN7_PASS,
    [string]$GuestDir = 'C:\Users\Public\pigtest',
    [string]$OutRoot = '',
    [int]$TimeoutMinutes = 5,
    [switch]$DryRun,
    [switch]$ValidateOnly
)

$ErrorActionPreference = 'Stop'

$script:ensuredGuestDirs = @{}

# $PSScriptRoot is empty inside the param block, so fill the defaults here.
if (-not $Exe) { $Exe = Join-Path $PSScriptRoot '..\..\..\pig-win7-amd64.exe' }
if (-not $Manifest) { $Manifest = Join-Path $PSScriptRoot 'win7-detailed-tests.json' }
if (-not $OutRoot) { $OutRoot = Join-Path $PSScriptRoot 'runs' }

# Local credentials file. It must only set environment variables.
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
        # Workstation reports "running" for a live Tools service and
        # "installed" in some versions. Both are ready for guest operations.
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

function Ensure-GuestDir {
    param([string]$Path)
    $null = & $Vmrun -T ws -gu $GuestUser -gp $GuestPass directoryExistsInGuest $Vmx $Path 2>&1
    if ($LASTEXITCODE -ne 0) {
        Invoke-Guest createDirectoryInGuest $Vmx $Path | Out-Null
        Write-Host "Created guest directory: $Path"
    }
}

function Ensure-GuestDirPath {
    param([string]$Path)
    if (-not $Path) { return }
    if ($script:ensuredGuestDirs.ContainsKey($Path)) { return }
    if ($Path -match '^[A-Za-z]:\\?$') { return }
    $parent = Split-Path $Path -Parent
    if ($parent -and $parent -ne $Path) { Ensure-GuestDirPath $parent }
    Ensure-GuestDir $Path
    $script:ensuredGuestDirs[$Path] = $true
}

function Copy-GuestOut {
    param([string]$GuestOut, [string]$HostOut)
    New-Item -ItemType Directory -Force $HostOut | Out-Null
    try {
        $listing = Invoke-Guest listDirectoryInGuest $Vmx $GuestOut
    } catch {
        Write-Warning "Cannot list guest directory: $($_.Exception.Message)"
        return
    }
    foreach ($line in $listing) {
        $name = "$line".Trim()
        if (-not $name) { continue }
        if ($name -match '^(\.|\.\.)$') { continue }
        if ($name -match '^(Directory list|Total)') { continue }
        $leaf = Split-Path $name -Leaf
        if (-not $leaf) { continue }
        $guestFile = if ($name -match '^[A-Za-z]:') { $name } else { Join-Path $GuestOut $name }
        try {
            Invoke-Guest CopyFileFromGuestToHost $Vmx $guestFile (Join-Path $HostOut $leaf) | Out-Null
        } catch {
            Write-Warning "Cannot copy guest file: $guestFile"
        }
    }
}

# Static checks.
foreach ($check in @(
    @{ Path = $Vmrun; Label = 'vmrun' },
    @{ Path = $Vmx; Label = 'VMX' },
    @{ Path = $Exe; Label = 'test executable' },
    @{ Path = $Manifest; Label = 'test manifest' }
)) {
    if (-not (Test-Path $check.Path)) { Stop-WithError "Cannot find $($check.Label): $($check.Path)" }
}
$Vmrun = (Resolve-Path $Vmrun).Path
$Vmx = (Resolve-Path $Vmx).Path
$Exe = (Resolve-Path $Exe).Path
$Manifest = (Resolve-Path $Manifest).Path

try {
    $manifestData = Get-Content -Raw $Manifest | ConvertFrom-Json
} catch {
    Stop-WithError "Cannot parse test manifest: $($_.Exception.Message)"
}
$tests = @($manifestData.tests)
if ($tests.Count -eq 0) { Stop-WithError "Test manifest has no tests: $Manifest" }
foreach ($t in $tests) {
    if (-not $t.name -or $t.name -notmatch '^[A-Za-z0-9_.-]+$') { Stop-WithError "Invalid test name: $($t.name)" }
    if (-not $t.command) { Stop-WithError "Test has no command: $($t.name)" }
}

# Validate only. Does not start the VM and does not need credentials.
if ($ValidateOnly) {
    Write-Host "vmrun:    $Vmrun"
    Write-Host "vmx:      $Vmx"
    Write-Host "exe:      $Exe"
    Write-Host "manifest: $Manifest ($($tests.Count) tests)"
    if ($GuestUser -and $GuestPass) { Write-Host "guest credentials: set" }
    else { Write-Host "guest credentials: missing" -ForegroundColor Yellow }
    Write-Host "VM running: $(Test-VmRunning)"
    exit 0
}

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$runDir = Join-Path $OutRoot $stamp
$guestRunDir = "$GuestDir\run-$stamp"
New-Item -ItemType Directory -Force $runDir | Out-Null
Copy-Item $Manifest (Join-Path $runDir 'win7-tests.json') -Force

# Generate the guest batch file from the manifest.
$batch = New-Object System.Text.StringBuilder
[void]$batch.AppendLine('@echo off')
[void]$batch.AppendLine("set GUESTDIR=$guestRunDir")
[void]$batch.AppendLine('set OUT=%GUESTDIR%\out')
[void]$batch.AppendLine('taskkill /f /im pig.exe >nul 2>&1')
[void]$batch.AppendLine('if exist "%OUT%" rmdir /s /q "%OUT%"')
[void]$batch.AppendLine('mkdir "%OUT%"')
[void]$batch.AppendLine('ver > "%OUT%\sysinfo.txt"')
[void]$batch.AppendLine('wmic os get Caption,Version,BuildNumber /value >> "%OUT%\sysinfo.txt" 2>&1')
[void]$batch.AppendLine('wmic computersystem get TotalPhysicalMemory /value >> "%OUT%\sysinfo.txt" 2>&1')
[void]$batch.AppendLine('where git >> "%OUT%\sysinfo.txt" 2>&1')
[void]$batch.AppendLine('where node >> "%OUT%\sysinfo.txt" 2>&1')
[void]$batch.AppendLine('where go >> "%OUT%\sysinfo.txt" 2>&1')
[void]$batch.AppendLine('where powershell >> "%OUT%\sysinfo.txt" 2>&1')
[void]$batch.AppendLine('set "PIG=%GUESTDIR%\pig.exe"')
[void]$batch.AppendLine('> "%OUT%\summary.txt" echo.')
foreach ($t in $tests) {
    $name = $t.name
    [void]$batch.AppendLine('setlocal')
    [void]$batch.AppendLine('cd /d "%GUESTDIR%"')
    [void]$batch.AppendLine("echo $name > ""%OUT%\current.txt""")
    if ($t.cwd) { [void]$batch.AppendLine("cd /d ""$($t.cwd)""") }
    if ($t.env) {
        foreach ($key in $t.env.PSObject.Properties.Name) {
            if ($key -notmatch '^[A-Za-z_][A-Za-z0-9_]*$') { Stop-WithError "Invalid environment variable name: $key" }
            [void]$batch.AppendLine("set ""$key=$($t.env.$key)""")
        }
    }
    [void]$batch.AppendLine("$($t.command) > ""%OUT%\$name.log"" 2>&1")
    [void]$batch.AppendLine("echo $name=%ERRORLEVEL% >> ""%OUT%\summary.txt""")
    [void]$batch.AppendLine('endlocal')
}
[void]$batch.AppendLine('echo done=1 > "%OUT%\done.txt"')

$batchPath = Join-Path $runDir 'run-tests.cmd'
Set-Content -Path $batchPath -Value $batch.ToString() -Encoding ASCII

if ($DryRun) {
    Write-Host "DryRun: generated $batchPath"
    Get-Content $batchPath
    exit 0
}

if (-not $GuestUser) { Stop-WithError "WIN7_USER is not set. Set it in the environment or config.local.ps1" }
if (-not $GuestPass) { Stop-WithError "WIN7_PASS is not set. Set it in the environment or config.local.ps1" }

# Start the VM if needed. The harness never stops it and never touches snapshots.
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

$TimeoutMinutes = [Math]::Max(1, $TimeoutMinutes)
$runStart = Get-Date
$exeHash = (Get-FileHash $Exe -Algorithm SHA256).Hash
$timeout = $false
$harnessError = $null
$results = @()

try {
    Ensure-GuestDir $GuestDir
    Ensure-GuestDirPath $guestRunDir

    foreach ($fixture in @($manifestData.fixtureDirs)) {
        if (-not $fixture -or -not $fixture.host) { continue }
        $hostFixture = [IO.Path]::GetFullPath((Join-Path (Split-Path $Manifest -Parent) $fixture.host))
        if (-not (Test-Path -LiteralPath $hostFixture)) { throw "Cannot find fixture directory: $hostFixture" }
        $guestFixture = "$guestRunDir\$($fixture.guest)"
        Ensure-GuestDirPath $guestFixture
        foreach ($file in Get-ChildItem -LiteralPath $hostFixture -Recurse -File) {
            $relative = $file.FullName.Substring($hostFixture.Length).TrimStart('\', '/')
            $guestFile = Join-Path $guestFixture $relative
            Ensure-GuestDirPath (Split-Path $guestFile -Parent)
            Invoke-Guest CopyFileFromHostToGuest $Vmx $file.FullName $guestFile | Out-Null
        }
        Write-Host "Copied fixture $($fixture.guest)"
    }

    Write-Host "Copying test files"
    Invoke-Guest CopyFileFromHostToGuest $Vmx $Exe "$guestRunDir\pig.exe" | Out-Null
    Invoke-Guest CopyFileFromHostToGuest $Vmx $batchPath "$guestRunDir\run-tests.cmd" | Out-Null

    Write-Host "Running $($tests.Count) tests, timeout $TimeoutMinutes min"
    Invoke-Guest runProgramInGuest $Vmx -noWait 'C:\Windows\System32\cmd.exe' /c "$guestRunDir\run-tests.cmd" | Out-Null

    $deadline = (Get-Date).AddMinutes($TimeoutMinutes)
    $done = $false
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 3
        try {
            $null = & $Vmrun -T ws -gu $GuestUser -gp $GuestPass fileExistsInGuest $Vmx "$guestRunDir\out\done.txt" 2>&1
            if ($LASTEXITCODE -eq 0) { $done = $true; break }
        } catch { }
    }
    if (-not $done) { $timeout = $true }

    $finishedAt = Get-Date
    $outDir = Join-Path $runDir 'guest-out'
    Copy-GuestOut "$guestRunDir\out" $outDir
    if ($done) {
        try { Invoke-Guest deleteDirectoryInGuest $Vmx $guestRunDir | Out-Null } catch { }
    }
    if ($timeout) {
        try { Invoke-Vm captureScreen $Vmx (Join-Path $runDir 'screen.png') | Out-Null } catch { }
    }

    $summaryPath = Join-Path $outDir 'summary.txt'
    $exitMap = @{}
    if (Test-Path $summaryPath) {
        foreach ($line in (Get-Content $summaryPath -ErrorAction SilentlyContinue)) {
            if ("$line" -match '^(?<name>[^=\s]+)=(?<code>-?\d+)\s*$') {
                $exitMap[$Matches.name] = [int64]$Matches.code
            }
        }
    }
    $current = ''
    $currentPath = Join-Path $outDir 'current.txt'
    if (Test-Path $currentPath) { $current = (Get-Content $currentPath -Raw).Trim() }

    foreach ($t in $tests) {
        $name = $t.name
        $exit = $null
        if ($exitMap.ContainsKey($name)) { $exit = $exitMap[$name] }
        $logPath = Join-Path $outDir "$name.log"
        $log = ''
        if (Test-Path $logPath) { $log = Get-Content -Raw $logPath -ErrorAction SilentlyContinue }
        $ok = $true
        $messages = @()
        if ($timeout -and $name -eq $current) {
            $ok = $false
            $messages += 'timed out at this test'
        }
        if ($null -eq $exit) {
            $ok = $false
            $messages += 'no exit code, test did not finish'
        } else {
            if ($null -ne $t.expectExit -and $exit -ne [int64]$t.expectExit) {
                $ok = $false
                $messages += "exit $exit, expected $($t.expectExit)"
            }
            if ($t.expectContains) {
                foreach ($needle in @($t.expectContains)) {
                    if ($log -notmatch [regex]::Escape([string]$needle)) {
                        $ok = $false
                        $messages += "output is missing '$needle'"
                    }
                }
            }
            if ($t.expectNotContains) {
                foreach ($needle in @($t.expectNotContains)) {
                    if ($log -match [regex]::Escape([string]$needle)) {
                        $ok = $false
                        $messages += "output must not contain '$needle'"
                    }
                }
            }
        }
        $results += [pscustomobject]@{
            name = $name
            ok = $ok
            exit = $exit
            message = ($messages -join '; ')
            log = $logPath
        }
    }
} catch {
    $harnessError = $_.Exception.Message
}

if ($harnessError) {
    Write-Host "ERROR: $harnessError" -ForegroundColor Red
    exit 2
}

$passCount = @($results | Where-Object { $_.ok }).Count
$failCount = @($results | Where-Object { -not $_.ok }).Count

$report = [ordered]@{
    startedAt = $runStart.ToString('o')
    finishedAt = $finishedAt.ToString('o')
    timeout = $timeout
    vm = $Vmx
    exe = $Exe
    exeSha256 = $exeHash
    guestUser = $GuestUser
    guestDir = $GuestDir
    passed = $passCount
    failed = $failCount
    tests = $results
    runDir = $runDir
}
$json = $report | ConvertTo-Json -Depth 6
[IO.File]::WriteAllText((Join-Path $runDir 'report.json'), $json, (New-Object System.Text.UTF8Encoding($false)))

Write-Host ''
foreach ($r in $results) {
    if ($r.ok) {
        Write-Host ("PASS {0} exit={1}" -f $r.name, $r.exit) -ForegroundColor Green
    } else {
        Write-Host ("FAIL {0} exit={1} {2}" -f $r.name, $r.exit, $r.message) -ForegroundColor Red
    }
}
Write-Host ("Summary: {0} passed, {1} failed" -f $passCount, $failCount)
Write-Host "Results: $runDir"
if ($failCount -gt 0) { exit 1 }
exit 0
