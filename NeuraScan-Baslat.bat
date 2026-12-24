@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title NeuraScan

rem Ilk acilista sanal ortam kurulur; sonra yalnizca requirements.txt degistiginde yeniden yuklenir.
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto setup
rem Yarida kesilen bir kurulumda python var, pip yoktur; o zaman ortam bastan kurulur.
"%PY%" -m pip --version >nul 2>nul
if "%errorlevel%"=="0" goto packages

:setup
rem Cokme kodlari eksi sayidir; bu yuzden cikis kodu hep 0 ile karsilastirilir.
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
%FOUND% -m venv --clear .venv
if not "%errorlevel%"=="0" goto failed

:packages
fc /b requirements.txt .venv\kurulu-requirements.txt >nul 2>nul
if "%errorlevel%"=="0" goto run
echo Paketler yukleniyor. Ilk kurulumda ve guncellemeden sonra bir kez yapilir; birkac dakika surer, internet gerekir...
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt
if not "%errorlevel%"=="0" goto failed
copy /y requirements.txt .venv\kurulu-requirements.txt >nul

:run
"%PY%" -m backend %*
if not "%errorlevel%"=="0" goto failed
exit /b 0

:failed
echo.
echo NeuraScan baslatilamadi. Yukaridaki iletiye bak.
pause
exit /b 1
