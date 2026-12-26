import os
import uuid

import pytest
from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import MongoClient

URI = os.environ.get("TEST_MONGODB_URI", "mongodb://127.0.0.1:27117")


@pytest.fixture(scope="session")
def client():
    with MongoClient(URI, serverSelectionTimeoutMS=5000) as connection:
        connection.admin.command("ping")
        yield connection


@pytest.fixture
def db(client):
    name = f"trim_test_{uuid.uuid4().hex[:12]}"
    yield client[name]
    client.drop_database(name)


@pytest.fixture
def saver(client, db):
    return MongoDBSaver(client, db_name=db.name)
