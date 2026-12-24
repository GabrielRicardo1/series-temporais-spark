import pytest

from tslib.spark import local_writes_supported


def pytest_configure(config):
    config.addinivalue_line("markers", "spark: needs a local SparkSession (Java 17+)")
    config.addinivalue_line("markers", "writes: Spark writes files (parquet, checkpoints, streaming)")


def pytest_collection_modifyitems(config, items):
    if local_writes_supported():
        return
    skip = pytest.mark.skip(reason="Spark writes need winutils.exe on Windows; they run in CI")
    for item in items:
        if "writes" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def spark():
    pytest.importorskip("pyspark")
    from tslib.spark import get_spark

    session = get_spark("tests", partitions=2, **{"spark.ui.enabled": "false"})
    yield session
    session.stop()
