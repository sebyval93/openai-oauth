@echo off
rem Double-click to run this fork's local build of openai-oauth.
rem Closing the window (or pressing q) stops the server.
title OpenAI OAuth (local build)
cd /d "%~dp0"

if not exist "packages\openai-oauth\dist\cli.js" (
	echo Local build not found, building it first...
	call bun install --frozen-lockfile && call bun run build
)

if exist "packages\openai-oauth\dist\cli.js" (
	node "packages\openai-oauth\dist\cli.js" %*
) else (
	echo.
	echo Build failed: packages\openai-oauth\dist\cli.js is still missing.
)

echo.
echo Server stopped. Press any key to close this window.
pause >nul
