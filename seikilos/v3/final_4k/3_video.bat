@echo off
set "BLENDER="
for /d %%D in ("%ProgramFiles%\Blender Foundation\Blender *") do if exist "%%D\blender.exe" set "BLENDER=%%D\blender.exe"
if not defined BLENDER (
  echo Blender was not found. Install Blender 5.3 or newer from blender.org
  pause
  exit /b 1
)
"%BLENDER%" -b -P "%~dp0render_4k.py" -- video
pause
