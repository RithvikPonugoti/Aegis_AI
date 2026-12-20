import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, URL

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

url = URL.create(
    drivername="postgresql+psycopg",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD") or None,
    host=os.getenv("DB_HOST", "/tmp"),
    port=int(os.getenv("DB_PORT", 5432)),
    database=os.getenv("DB_NAME", "aegis_ai")
)

engine = create_engine(url, pool_pre_ping=True)
