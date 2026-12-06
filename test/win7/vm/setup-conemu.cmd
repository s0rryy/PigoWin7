@echo off
cd /d "%~dp0"
mkdir conemu 2>nul
"%~dp07za.exe" x "%~dp0conemu-win7.7z" -o"%~dp0conemu" -y > "%~dp0conemu-extract.log" 2>&1
echo exit=%ERRORLEVEL% >> "%~dp0conemu-extract.log"
