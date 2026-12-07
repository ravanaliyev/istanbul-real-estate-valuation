"""Database connection and project folders, used by all scripts."""

import os
from pathlib import Path

# Postgres.app default (mac user, no password), can be changed with DATABASE_URL
DB_URL = os.getenv("DATABASE_URL", "postgresql+psycopg2://localhost:5432/emlak")
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SQL_DIR = BASE_DIR / "sql"
MODEL_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "figures"
