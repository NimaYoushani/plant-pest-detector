@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ========================================
echo           Starting Python App
echo ========================================
echo.

python "%~dp0app.py"
set "APP_EXIT_CODE=%ERRORLEVEL%"

echo.
if not "%APP_EXIT_CODE%"=="0" (
    echo The program finished with an error. Error code: %APP_EXIT_CODE%
    echo Check the messages above for details.
) else (
    echo The program has finished.
)

echo.
pause
endlocal
