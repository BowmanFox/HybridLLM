@echo off
rem Runs hybrid_llm.py with whatever Python 3 is installed.
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 "%~dp0hybrid_llm.py" %*
  exit /b %errorlevel%
)
where python >nul 2>nul
if %errorlevel%==0 (
  python "%~dp0hybrid_llm.py" %*
  exit /b %errorlevel%
)
echo Python 3 was not found. Install it with:   winget install Python.Python.3.12
echo then open a new terminal and run this again.
exit /b 1
