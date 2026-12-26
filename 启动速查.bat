@echo off
setlocal DisableDelayedExpansion
if not exist "%~dp0index.html" goto missing
if not exist "%~dp0assets\corpus.js" goto missing
if not exist "%~dp0assets\guide.js" goto missing
if not exist "%~dp0assets\semantic.js" goto missing
if not exist "%~dp0assets\pages\L7_18.webp" goto missing
start "" "%~dp0index.html"
exit /b %errorlevel%
:missing
echo Missing files. Copy the whole folder, then try again.
pause
exit /b 1
