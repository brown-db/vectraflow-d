import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "llm: integration tests that call a live LLM API (skip with -m 'not llm')",
    )


@pytest.fixture(scope='session')
def synthetic_dataset_paths(tmp_path_factory):
    from tests.helpers.synthetic_data import write_inputs
    return write_inputs(tmp_path_factory.mktemp('synthetic-inputs'))


@pytest.fixture(autouse=True)
def local_test_datasets(monkeypatch, synthetic_dataset_paths):
    """Tests never read hydrated tweets or real news, even in a research checkout."""
    capture, mide = synthetic_dataset_paths
    monkeypatch.setenv('VECTRAFLOW_W2E_CAPTURE', str(capture))
    monkeypatch.setenv('VECTRAFLOW_MIDE_TSV', str(mide))
    from tests.helpers import replay
    monkeypatch.setattr(replay, 'DATA', mide)
