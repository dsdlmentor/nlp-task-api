import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    # `with` прогоняет lifespan (загрузку табличной модели) до и после теста.
    with TestClient(app) as test_client:
        yield test_client
