@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title NeuraScan

rem Ilk acilista sanal ortam kurulur; sonra yalnizca requirements.txt degistiginde yeniden yuklenir.
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto packages

set "FOUND="
for %%V in (3.13 3.12 3.11) do if not defined FOUND (
    py -%%V -c "import sys" >nul 2>nul && set "FOUND=py -%%V"
)
if not defined FOUND (
    python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul && set "FOUND=python"
)
if not defined FOUND (
    echo Python 3.11 veya daha yeni bir surum bulunamadi.
    echo https://www.python.org/downloads/ adresinden kur ve "Add python.exe to PATH" kutusunu isaretle.
    goto failed
)
echo Sanal ortam hazirlaniyor...
%FOUND% -m venv .venv
if errorlevel 1 goto failed

:packages
fc /b requirements.txt .venv\kurulu-requirements.txt >nul 2>nul
if not errorlevel 1 goto run
echo Paketler yukleniyor. Ilk seferde birkac dakika surer ve internet gerekir...
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
copy /y requirements.txt .venv\kurulu-requirements.txt >nul

:run
"%PY%" -m backend %*
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo NeuraScan baslatilamadi. Yukaridaki iletiye bak.
pause
exit /b 1
