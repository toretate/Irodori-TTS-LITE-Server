@echo off
cd /d "%~dp0"

echo ===================================================
echo Starting Irodori-TTS-Server with GPU support...
echo ===================================================

uv run --extra cu128 --extra lite irodori-openai-tts

pause
