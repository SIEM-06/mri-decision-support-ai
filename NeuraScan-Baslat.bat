@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title NeuraScan

rem ZIP dosyasinin icinden calistirilinca Windows yalnizca bu dosyayi gecici bir klasore cikarir.
if not exist "requirements.txt" (
    echo NeuraScan dosyalari bu klasorde yok. Once ZIP dosyasini bir klasore cikar ^(sag tik, Tumunu ayikla^),
    echo sonra o klasordeki NeuraScan-Baslat.bat dosyasini calistir.
    goto failed
)

rem Ilk acilista sanal ortam kurulur; sonra yalnizca requirements.txt degistiginde yeniden yuklenir.
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto setup
rem Yarida kesilen bir kurulumda python var, pip yoktur; o zaman ortam bastan kurulur.
rem Bir kez acilamamasi yetmez: dosya o an baska bir programca (or. virus taramasi) tutuluyor olabilir ve calisan
rem bir ortami silmek yeniden internet ister. Bu yuzden silmeden once birer saniye arayla uc kez denenir.
for %%N in (1 2 3) do (
    "%PY%" -m pip --version >nul 2>nul && goto known
    ping -n 2 127.0.0.1 >nul
)
goto setup

:known
rem Paketleri bir kez kurulmus ortam calisiyor demektir; Python surumu ne olursa olsun korunur. Kurulumu hic bitmemis
rem ortam desteklenmeyen bir Python ile yapildiysa (pip surumu "(python 3.14)" yazar) bastan kurulur.
if exist ".venv\kurulu-requirements.txt" goto packages
"%PY%" -m pip --version 2>nul | findstr /r /c:"(python 3\.1[123])" >nul
if "%errorlevel%"=="0" goto packages

:setup
rem Cokme kodlari eksi sayidir; bu yuzden cikis kodu hep 0 ile karsilastirilir.
rem 3.14 ve sonrasi olmaz: DICOM paketlerinden pyjpegls'in o surumler icin hazir Windows dosyasi yok. 32 bit de olmaz.
set "OK=import sys; sys.exit(not ((3, 11) <= sys.version_info[:2] <= (3, 13) and sys.maxsize > 2**32))"
set "FOUND="
for %%V in (3.13 3.12 3.11) do if not defined FOUND (
    py -%%V -c "%OK%" >nul 2>nul && set "FOUND=py -%%V"
)
if not defined FOUND (
    python -c "%OK%" >nul 2>nul && set "FOUND=python"
)
rem Programla birlikte kopyalanmis bir python klasoru varsa o da olur; paketler yine .venv icine kurulur.
if not defined FOUND if exist "python\python.exe" set "FOUND=python\python.exe"
if not defined FOUND (
    echo Uygun bir Python bulunamadi. 64 bit Python 3.13 gerekir ^(3.11 ve 3.12 de olur; 3.14 ve sonrasi henuz olmaz^).
    echo Kurmak icin: Baslat menusunde "cmd" yazip ac, su satiri calistir, sonra bu dosyayi yeniden ac:
    echo     winget install -e --id Python.Python.3.13
    echo Ya da https://www.python.org/downloads/windows/ sayfasindan 3.13 "Windows installer (64-bit)" dosyasini kur.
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
if not "%errorlevel%"=="0" goto offline
copy /y requirements.txt .venv\kurulu-requirements.txt >nul

:run
"%PY%" -m backend %*
if not "%errorlevel%"=="0" goto failed
exit /b 0

:offline
echo.
echo Paketler yuklenemedi. Internet baglantini kontrol et. NeuraScan baska bir pencerede aciksa once onu kapat.
echo Diskte birkac GB bos yer olsun. Klasorun yolu cok uzunsa klasoru C:\NeuraScan gibi kisa bir yere tasi.
echo Sonra bu dosyayi yeniden calistir; kurulum kaldigi yerden surer. Vakalarin silinmedi.

:failed
echo.
echo NeuraScan baslatilamadi. Yukaridaki iletiye bak.
pause
exit /b 1
