"""Settings shared by every script: database connection and project folders."""

import os
from pathlib import Path

# Postgres.app default: your macOS user, no password. Override with the DATABASE_URL environment variable.
DB_URL = os.getenv("DATABASE_URL", "postgresql+psycopg2://localhost:5432/emlak")
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "figures"
