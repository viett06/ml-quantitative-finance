import os
import tempfile
from pathlib import Path

import pytest

# Settings are read at import time: point the app at a throwaway SQLite file before importing it.
_DB_FILE = Path(tempfile.mkdtemp()) / "test.db"
os.environ.update({
    "DB_USER": "test", "DB_PASSWORD": "test", "DB_HOST": "localhost", "DB_PORT": "5432", "DB_NAME": "test",
    "DATABASE_URL": f"sqlite:///{_DB_FILE}",
    "DRIFT_MIN_SAMPLES": "5",
})


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from app.db.base_model import target_metadata
    from app.db.session import engine
    from app.main import app

    target_metadata.drop_all(engine)
    target_metadata.create_all(engine)
    with TestClient(app) as test_client:
        yield test_client
