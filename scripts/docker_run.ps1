# Start the Puls-Events stack (API :8000 + UI :8501) via docker compose.
# Run from the project root: .\scripts\docker_run.ps1
#
# Prerequisites (checked below):
#   - .env at the project root (MISTRAL_API_KEY, ADMIN_API_KEY, MISTRAL_TEMPERATURE)
#   - data/index/faiss/ and data/processed/events.parquet (bind-mounted into api)

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".env")) {
    Write-Error ".env introuvable. Copie .env.example en .env et renseigne MISTRAL_API_KEY."
}
if (-not (Test-Path "data/index/faiss")) {
    Write-Error "data/index/faiss introuvable. Construis d'abord l'index : uv run python scripts/build_index.py"
}

Write-Host "Lancement de la stack..." -ForegroundColor Cyan
Write-Host "  API     : http://localhost:8000  (Swagger : /docs)" -ForegroundColor Gray
Write-Host "  UI      : http://localhost:8501" -ForegroundColor Gray
Write-Host "Premier run : le reranker (~2.3 Go) se telecharge dans le volume hf_cache (UI dispo apres)." -ForegroundColor Yellow

docker compose up
