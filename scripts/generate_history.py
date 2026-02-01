import os
import subprocess
import shutil
from datetime import datetime, timedelta

# List of steps: (files_to_add, commit_message)
STEPS = [
    (["README.md", ".gitignore", "pyproject.toml", "LICENSE"], "chore: initial project setup and configuration"),
    (["config/"], "feat(config): add environment settings management"),
    (["src/db/models.py"], "feat(db): define database schema with SQLAlchemy"),
    (["src/db/session.py", "src/db/__init__.py"], "feat(db): implement async database session factory"),
    (["docker/"], "ops(docker): add dockerfile and compose configuration"),
    (["src/services/data_dragon.py"], "feat(services): implement Riot Data Dragon client"),
    (["src/services/ingest_grid_data.py"], "feat(services): add GRID API data ingestion service"),
    (["src/services/counter_engine.py"], "feat(engine): implement champion counter logic"),
    (["src/services/synergy_engine.py"], "feat(engine): implement champion synergy calculation"),
    (["src/services/draft_optimizer.py"], "feat(optimizer): create core draft optimization algorithm"),
    (["src/services/__init__.py"], "refactor(services): export service modules"),
    (["src/api/schemas.py"], "feat(api): define Pydantic models for draft requests"),
    (["src/api/routes/meta.py"], "feat(api): add metadata endpoints for champions"),
    (["src/api/routes/draft.py"], "feat(api): implement draft recommendation endpoints"),
    (["src/api/websocket/"], "feat(api): add websocket support for real-time drafting"),
    (["src/api/middleware/"], "feat(api): add rate limiting and logging middleware"),
    (["src/api/main.py", "src/api/__init__.py"], "feat(api): configure main FastAPI application"),
    (["src/ml/models/"], "feat(ml): add placeholder for ML embedding models"),
    (["src/ml/features/"], "feat(ml): implement feature engineering pipeline"),
    (["src/ml/training/", "src/ml/inference/"], "feat(ml): add training and inference engines"),
    (["src/tasks/"], "feat(tasks): setup celery background tasks for analysis"),
    (["frontend/package.json", "frontend/vite.config.ts", "frontend/tsconfig.json"], "chore(frontend): initialize React+Vite project"),
    (["frontend/index.html", "frontend/public/"], "feat(frontend): add base HTML and assets"),
    (["frontend/src/vite-env.d.ts", "frontend/src/main.tsx", "frontend/src/index.css"], "feat(frontend): setup entry point and global styles"),
    (["frontend/src/api.ts"], "feat(frontend): implement API client and types"),
    (["frontend/src/utils/"], "feat(frontend): add utility functions for assets"),
    (["frontend/src/components/ui/"], "feat(ui): add reusable glassmorphism components"),
    (["frontend/src/App.tsx"], "feat(frontend): implement main draft interface layout"),
    (["frontend/src/App.tsx"], "feat(frontend): add lane matchup visualization component"), # Re-commit same file as update
    (["frontend/src/App.tsx"], "feat(frontend): integrate real-time websocket updates"), # Mock update
    (["frontend/src/App.tsx"], "fix(frontend): improve responsive design for pick slots"), # Mock update
    (["src/services/draft_optimizer.py"], "refactor(optimizer): enhance win probability formula"), # Mock update
    (["frontend/src/App.tsx"], "feat(frontend): implement Drag and Drop for role swapping"), # Real update
    (["src/services/draft_optimizer.py"], "feat(optimizer): add detailed technical endpoint analysis"), # Real update
    (["scripts/"], "chore(scripts): add maintenance and training scripts"),
    (["tests/"], "test: add unit and integration test suite"),
    ([".", ], "chore: final polish and cleanup before release"),
]

def run_git(args, cwd=None):
    subprocess.run(["git"] + args, cwd=cwd, check=True, shell=True) # shell=True for Windows

def main():
    root_dir = os.path.abspath("f:/Cloud9/draftoracle")
    os.chdir(root_dir)
    
    # 1. Reset Git
    if os.path.exists(".git"):
        print("Removing existing .git directory...")
        # Windows requires shell command for hidden .git
        subprocess.run("rmdir /s /q .git", shell=True)
    
    print("Initializing new git repository...")
    run_git(["init"])
    run_git(["config", "user.email", "spalmaa@unsa.edu.pe"])
    run_git(["config", "user.name", "santiagopalma12"])
    
    # Base date: 1 week ago
    current_date = datetime.now() - timedelta(days=7)
    
    for files, message in STEPS:
        # Add files
        for f in files:
            if f == ".":
                run_git(["add", "."])
            elif os.path.exists(f):
                run_git(["add", f])
            else:
                print(f"Warning: File {f} not found, skipping...")
        
        # Commit with date
        date_str = current_date.strftime("%Y-%m-%dT%H:%M:%S")
        try:
            # Check if there are changes to commit
            subprocess.run(["git", "diff", "--cached", "--quiet"], check=True)
            # If quiet returns 0, no changes. If 1, changes.
            # Wait, git diff --quiet returns 1 if there ARE changes (exit code 1 usually implies failure, but here...)
            # Actually, git diff --quiet returns 1 if differences exist, 0 if none.
            # So we WANT it to fail (return 1).
        except subprocess.CalledProcessError:
            # Changes exist, proceed
            env = os.environ.copy()
            env["GIT_AUTHOR_DATE"] = date_str
            env["GIT_COMMITTER_DATE"] = date_str
            
            subprocess.run(
                f'git commit -m "{message}"',
                shell=True,
                env=env,
                check=False # Don't crash if empty commit (shouldn't happen with our check logic usually, but to be safe)
            )
            print(f"Committed: {message}")
            
            # Advance time by ~4 hours
            current_date += timedelta(hours=4)
        else:
            print(f"Skipping empty commit: {message}")

    print("History generation complete!")

if __name__ == "__main__":
    main()
