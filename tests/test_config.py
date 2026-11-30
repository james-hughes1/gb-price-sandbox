from pathlib import Path

from gb_price_sandbox.config import Settings


def test_defaults_when_env_empty():
    s = Settings.from_env({})
    assert s == Settings()


def test_env_overrides():
    s = Settings.from_env({"GBPS_DATA_DIR": "/tmp/x", "GBPS_HTTP_TIMEOUT": "5"})
    assert s.data_dir == Path("/tmp/x")
    assert s.http_timeout == 5.0


def test_database_url_from_env():
    url = "postgresql+psycopg://u:p@h/db"
    assert Settings.from_env({"GBPS_DATABASE_URL": url}).database_url == url
    # Unset or empty both mean "no database".
    assert Settings.from_env({"GBPS_DATABASE_URL": ""}).database_url is None


def test_repr_hides_the_database_url():
    assert "secret" not in repr(Settings(database_url="postgresql://u:secret@h/db"))
