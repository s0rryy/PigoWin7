@echo off
set NAME=%~1
if "%NAME%"=="" set NAME=tui-test
set LOGDIR=C:\Users\Public\pigtest\conemu-logs\%NAME%
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
set PIG_HOME=C:\Users\Public\pigtest\tui-home
if exist "%PIG_HOME%" rmdir /s /q "%PIG_HOME%" 2>nul
if exist "%PIG_HOME%" (
  ping 127.0.0.1 -n 2 >nul
  rmdir /s /q "%PIG_HOME%" 2>nul
)
if exist "%PIG_HOME%" (
  echo Cannot reset %PIG_HOME% > "%~dp0tui-reset.error"
  exit /b 2
)
mkdir "%PIG_HOME%"
set PIG_CODING_AGENT_DIR=
set PI_CODING_AGENT_DIR=
set PI_HOME=
"%~dp0conemu\ConEmu64.exe" -LoadCfgFile "%~dp0conemu\ConEmu.xml" -AnsiLog "%LOGDIR%" -Title PiGTui -QuitOnClose -run "C:\Users\Public\pigtest\pig-win7-amd64.exe"
