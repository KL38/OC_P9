# Build the Puls-Events images (API + UI) via docker compose.
# Run from the project root: .\scripts\docker_build.ps1
#
# The API image is heavy (torch cu128 + transformers + faiss) — the first build
# downloads and compiles the wheels, so expect a few minutes. uv's cache makes
# subsequent builds fast.

$ErrorActionPreference = "Stop"

Write-Host "Construction des images Puls-Events (api + ui)..." -ForegroundColor Cyan
docker compose build

Write-Host "Build termine. Lancer la stack : .\scripts\docker_run.ps1" -ForegroundColor Green
