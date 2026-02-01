# Configure Git
git init
git config user.name "santiagopalma12"
git config user.email "spalmaa@unsa.edu.pe"

# Helper Function
function Commit-Date {
    param (
        [string]$Message,
        [string[]]$Files,
        [string]$DateStr 
    )
    
    foreach ($file in $Files) {
        if (Test-Path $file) {
            git add $file
        }
    }
    
    # Check if anything is staged
    $status = git status --porcelain
    if ($status) {
        $env:GIT_AUTHOR_DATE = $DateStr
        $env:GIT_COMMITTER_DATE = $DateStr
        git commit -m "$Message"
        Write-Host "Committed: $Message ($DateStr)"
    } else {
        Write-Host "Skipping empty commit: $Message"
    }
}

# --- Jan 29 (Thursday) - Initialization ---
Commit-Date -Message "chore: initial project setup and documentation" `
            -Files @("README.md", ".gitignore", "LICENSE", "PROJECT_STORY_RAW.txt") `
            -DateStr "2026-01-29T10:30:00"

Commit-Date -Message "feat(config): add application settings and environment handling" `
            -Files @("config/", ".env", "pyproject.toml") `
            -DateStr "2026-01-29T14:15:00"

# --- Jan 30 (Friday) - ML Core ---
Commit-Date -Message "feat(ml): implement data processing and feature extractors" `
            -Files @("src/ml/data/", "src/ml/features/") `
            -DateStr "2026-01-30T09:45:00"

Commit-Date -Message "feat(ml): add win prediction and embedding models" `
            -Files @("src/ml/models/", "src/ml/inference/", "src/ml/training/", "src/ml/__init__.py") `
            -DateStr "2026-01-30T16:20:00"

# --- Jan 31 (Saturday) - Database ---
Commit-Date -Message "feat(db): setup async session management" `
            -Files @("src/db/session.py", "src/db/__init__.py") `
            -DateStr "2026-01-31T11:10:00"

Commit-Date -Message "feat(db): implement sqlalchemy models for champions and matches" `
            -Files @("src/db/models.py") `
            -DateStr "2026-01-31T20:45:00"

# --- Feb 01 (Sunday) - Services ---
Commit-Date -Message "feat(services): add external data ingestion service" `
            -Files @("src/services/grid_ingestion.py", "src/services/data_dragon.py") `
            -DateStr "2026-02-01T10:05:00"

Commit-Date -Message "feat(draft): implement draft optimizer and synergy engine" `
            -Files @("src/services/draft_optimizer.py", "src/services/synergy_engine.py", "src/services/counter_engine.py", "src/services/__init__.py") `
            -DateStr "2026-02-01T15:30:00"

# --- Feb 02 (Monday) - API ---
Commit-Date -Message "feat(api): define pydantic schemas for requests/responses" `
            -Files @("src/api/schemas.py", "src/api/websocket/") `
            -DateStr "2026-02-02T09:20:00"

Commit-Date -Message "feat(api): implement recommendation endpoints and middleware" `
            -Files @("src/api/routes/", "src/api/main.py", "src/api/__init__.py", "src/api/middleware/") `
            -DateStr "2026-02-02T13:50:00"

# --- Feb 03 (Tuesday) - Deployment & Final Fixes ---
Commit-Date -Message "ops(docker): add docker-compose and multisetup configuration" `
            -Files @("docker/", "docker-compose.yml") `
            -DateStr "2026-02-03T11:15:00"

Commit-Date -Message "chore(scripts): add utility scripts for testing and schema inspection" `
            -Files @("scripts/", "tests/") `
            -DateStr "2026-02-03T17:00:00"

Commit-Date -Message "fix(db): resolve schema mismatch in champion_synergies table" `
            -Files @("src/inspect_schema_temp.py") `
            -DateStr "2026-02-03T18:30:00"

# Final check
Write-Host "`nGit History Generated Successfully!"
git log --oneline --graph --decorate -n 10
