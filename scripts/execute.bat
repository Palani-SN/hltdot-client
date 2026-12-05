@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem ===== Settings: edit these before use ==================================================
set "HF_TOKEN=PASTE_YOUR_HF_TOKEN_HERE"
rem      Hugging Face API key (huggingface.co/settings/tokens)
set "REGISTRY_ADDRESS=127.0.0.1:8000"
rem      the HLT-DOT registry server, HOST:PORT
set "ENV_NAME=hlt-dot-client"
rem      the conda environment to create and use
rem Do not commit this file with a real key in it.
rem ========================================================================================

rem Set up and run the HLT-DOT client (Windows). Standalone: everything is downloaded
rem while it runs, and hltdot itself is installed from PyPI. Run "execute.bat --help".

set "PY_VERSION=3.12"
set "TORCH=torch==2.6.0"
set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
set "MINIFORGE_DIR=%USERPROFILE%\miniforge3"
set "DEFAULT_REGISTRY=%REGISTRY_ADDRESS%"
if "%HF_TOKEN%"=="PASTE_YOUR_HF_TOKEN_HERE" set "HF_TOKEN="

rem --- arguments ------------------------------------------------------------------------
set "SETUP=0" & set "CLEAR=0" & set "REPLAY=" & set "MODEL=" & set "REGISTRY=" & set "OUTPUT="
:parse
if "%~1"=="" goto parsed
if /i "%~1"=="--setup"    ( set "SETUP=1" & shift & goto parse )
if /i "%~1"=="--clear"    ( set "CLEAR=1" & shift & goto parse )
if /i "%~1"=="--debug"    ( set "OUTPUT=--debug" & shift & goto parse )
if /i "%~1"=="--info"     ( set "OUTPUT=--info" & shift & goto parse )
if /i "%~1"=="--help"     goto usage
if /i "%~1"=="-h"         goto usage
if "%~2"=="" (
    echo error: %~1 needs a value, or is not an option
    echo.
    goto usage_error
)
if /i "%~1"=="--run"      ( set "REPLAY=%~2" & shift & shift & goto parse )
if /i "%~1"=="--model"    ( set "MODEL=%~2" & shift & shift & goto parse )
if /i "%~1"=="--registry" ( set "REGISTRY=%~2" & shift & shift & goto parse )
if /i "%~1"=="--hf-token" ( set "HF_TOKEN=%~2" & shift & shift & goto parse )
echo unknown option: %~1
echo.
goto usage_error
:parsed
if "%SETUP%%CLEAR%%REPLAY%"=="00" goto usage_error

rem --- --setup --------------------------------------------------------------------------
if "%SETUP%"=="0" goto after_setup

echo.
echo ==^> Setup 1/5: conda environment '%ENV_NAME%' (Python %PY_VERSION%)
call :find_conda
if defined CONDA_BAT goto have_conda
echo conda not found: installing Miniforge into %MINIFORGE_DIR%
set "INSTALLER=%TEMP%\Miniforge3-Windows-x86_64.exe"
curl -fL -o "%INSTALLER%" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe || goto fail
start "" /wait "%INSTALLER%" /InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /S /D=%MINIFORGE_DIR%
del "%INSTALLER%"
call :find_conda
if not defined CONDA_BAT goto fail
:have_conda
call :env_exists
if errorlevel 1 (
    call "%CONDA_BAT%" create -y -n "%ENV_NAME%" "python=%PY_VERSION%" || goto fail
) else (
    echo environment '%ENV_NAME%' already exists; reusing it
)
call "%CONDA_BAT%" activate "%ENV_NAME%" || goto fail
python -m pip install --upgrade pip || goto fail

echo.
echo ==^> Setup 2/5: PyTorch
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo no NVIDIA GPU found: the CPU build of torch is installed with hltdot in step 3
) else (
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    python -m pip install "%TORCH%" --index-url "%TORCH_INDEX%" || goto fail
)

echo.
echo ==^> Setup 3/5: hltdot from PyPI
python -m pip install --upgrade hltdot || goto fail
python -c "import importlib.metadata as m, torch; print('hltdot', m.version('hltdot'), '| torch', torch.__version__, '| GPU:', torch.cuda.is_available())" || goto fail

set "SAVE_REGISTRY=%REGISTRY%"
if not defined SAVE_REGISTRY set "SAVE_REGISTRY=%DEFAULT_REGISTRY%"
echo.
echo ==^> Setup 4/5: registry %SAVE_REGISTRY%
hltdot --registry "%SAVE_REGISTRY%" || goto fail

echo.
echo ==^> Setup 5/5: Hugging Face API key
if defined HF_TOKEN (
    hf auth login --token "%HF_TOKEN%" --force || goto fail
) else (
    hf auth whoami >nul 2>&1
    if errorlevel 1 (
        echo paste a token from https://huggingface.co/settings/tokens
        hf auth login || goto fail
    ) else (
        echo already signed in to Hugging Face; keeping that key
    )
)
echo For the gated models (gemma, llama), also accept the license on the model's Hugging Face page.
:after_setup

rem --- --run ----------------------------------------------------------------------------
if not defined REPLAY goto after_run
if "%SETUP%"=="0" call :activate_env || goto fail
set "ARGS=--replay "%REPLAY%""
if defined MODEL set "ARGS=!ARGS! --model "%MODEL%""
if defined REGISTRY set "ARGS=!ARGS! --to "%REGISTRY%""
if defined OUTPUT set "ARGS=!ARGS! %OUTPUT%"
echo.
echo ==^> Run: hltdot !ARGS!
hltdot !ARGS! || goto fail
:after_run

rem --- --clear --------------------------------------------------------------------------
if "%CLEAR%"=="0" goto after_clear
if "%SETUP%"=="0" if not defined REPLAY call :activate_env || goto fail
echo.
echo ==^> Clear: every model in the Hugging Face cache
set "MODELS="
for /f "delims=" %%m in ('hf cache ls -q -f type^=model') do (
    echo   %%m
    set "MODELS=!MODELS! %%m"
)
if defined MODELS (
    hf cache rm !MODELS! -y || goto fail
) else (
    echo the cache holds no models
)
:after_clear

rem --- how to use, after a setup ----------------------------------------------------------
if "%SETUP%"=="0" goto done
echo.
echo ========================================================================================
echo Setup done. Next:
echo.
echo   Replay a demo (you choose the model and the registry when it starts):
echo     %~nx0 --run demo.afraid --debug
echo.
echo   Replay with the model and the registry given, then free the model cache:
echo     %~nx0 --run demo.a_long_day_base --model qwen_3_1p7b --registry %SAVE_REGISTRY% --debug --clear
echo.
echo   Chat interactively:
echo     "%CONDA_BASE%\Scripts\activate.bat" %ENV_NAME%
echo     hltdot
echo.
echo   Demos: demo.minimal, demo.afraid, demo.a_long_day_base, demo.a_long_day_steered
echo   Models: hltdot --help, or https://pypi.org/project/hltdot/
echo ========================================================================================

:done
endlocal
exit /b 0

rem --- helpers ----------------------------------------------------------------------------
:find_conda
set "CONDA_BAT="
for /f "delims=" %%c in ('where conda.bat 2^>nul') do if not defined CONDA_BAT set "CONDA_BAT=%%c"
if not defined CONDA_BAT if exist "%MINIFORGE_DIR%\condabin\conda.bat" set "CONDA_BAT=%MINIFORGE_DIR%\condabin\conda.bat"
if defined CONDA_BAT for %%d in ("%CONDA_BAT%\..\..") do set "CONDA_BASE=%%~fd"
exit /b 0

:env_exists
call "%CONDA_BAT%" env list | findstr /b /c:"%ENV_NAME% " >nul
exit /b %errorlevel%

:activate_env
call :find_conda
if not defined CONDA_BAT goto not_set_up
call :env_exists || goto not_set_up
call "%CONDA_BAT%" activate "%ENV_NAME%"
exit /b %errorlevel%
:not_set_up
echo error: the '%ENV_NAME%' environment is not set up yet: run with --setup first
exit /b 1

:usage
call :print_usage
endlocal
exit /b 0
:usage_error
call :print_usage
endlocal
exit /b 1
:print_usage
echo Set up and run the HLT-DOT client.
echo.
echo   execute.bat [--setup] [--run REPLAY] [--clear] [options]
echo.
echo Steps (give any combination; they always run in this order):
echo   --setup            1 conda env "hlt-dot-client" (installs Miniforge first if conda is missing)
echo                      2 the CUDA build of torch, when an NVIDIA GPU is found
echo                      3 hltdot from PyPI
echo                      4 save the registry address
echo                      5 set the Hugging Face API key (stored once on this machine)
echo   --run REPLAY       replay a conversation: demo.minimal, demo.afraid,
echo                      demo.a_long_day_base, demo.a_long_day_steered, or a .json path
echo   --clear            delete EVERY model in the Hugging Face cache, so the next run
echo                      with another model starts with free disk space. The HF login is
echo                      kept. The cache is shared: on a machine that also runs the
echo                      HLT-DOT server, its models are deleted too.
echo.
echo Options:
echo   --registry HOST:PORT   with --setup: the address to save (default: REGISTRY_ADDRESS at the top);
echo                          with --run: stream to this registry instead of choosing one
echo   --model KEY            with --run: the model (otherwise you choose it when it starts)
echo   --hf-token TOKEN       with --setup: the HF API key, in place of HF_TOKEN at the top.
echo                          Editing HF_TOKEN keeps the key out of your command history
echo   --debug ^| --info       with --run: what hltdot shows under each reply
echo.
echo Examples:
echo   execute.bat --setup --registry 10.0.0.4:8000
echo   execute.bat --run demo.afraid --debug
echo   execute.bat --setup --run demo.afraid --clear
exit /b 0

:fail
echo.
echo Stopped: the step above failed.
endlocal
exit /b 1
