"""Release boundaries and explicit server-side input selection."""
import json
from pathlib import Path

import pytest

from vectraflow.pipeline.runtime import load_source
from vectraflow.pipeline.spec import PipelineSpec
from tests.test_pipeline_contract import example


def test_dataset_paths_are_explicit_and_missing_text_does_not_fall_back(monkeypatch, tmp_path):
    for dataset, variable, profile in [('w2e_cuba', 'VECTRAFLOW_W2E_CAPTURE', 'w2e_filter'),
                                      ('mide', 'VECTRAFLOW_MIDE_TSV', 'mide_windows')]:
        monkeypatch.setenv(variable, str(tmp_path / 'not-supplied'))
        source = PipelineSpec.model_validate(example(profile)).source
        with pytest.raises(ValueError, match='not distributed'):
            load_source(source)
        # A valid empty replay never opens external data.
        assert load_source(source.model_copy(update={'count': 0})) == []


def test_user_article_input_uses_maintained_timestamp_sort_and_slice(monkeypatch, tmp_path):
    path = tmp_path / 'articles.json'
    path.write_text(json.dumps({'articles': [
        {'id': 'later', 'text': 'Authored later input.', 'published_at': '2020-01-02'},
        {'id': 'earlier', 'text': 'Authored earlier input.', 'published_at': '2020-01-01'}]}))
    monkeypatch.setenv('VECTRAFLOW_W2E_CAPTURE', str(path))
    source = PipelineSpec.model_validate(example('w2e_filter')).source.model_copy(update={'count': 1})
    assert load_source(source)[0]['id'] == 'earlier'
    assert load_source(source.model_copy(update={'offset': 1}))[0]['id'] == 'later'


def test_export_drops_even_locally_present_excluded_assets_and_git_history(tmp_path):
    import subprocess
    from tools.export_release import export
    root = tmp_path / 'source'
    root.mkdir()
    subprocess.run(['git', 'init', '--quiet', str(root)], check=True)
    (root / 'release').mkdir()
    (root / 'release/excluded-content.json').write_text(json.dumps({'excluded_paths': ['examples/private.json'], 'excluded_patterns': ['examples/data/**']}))
    (root / 'examples').mkdir()
    (root / 'examples/private.json').write_text('AUTHORED excluded-content sentinel')
    (root / 'examples/data/renamed').mkdir(parents=True)
    (root / 'examples/data/renamed/input.bin').write_text('AUTHORED renamed excluded input')
    (root / 'README.md').write_text('Retained documentation')
    subprocess.run(['git', 'add', '.'], cwd=root, check=True)
    target = export(root, tmp_path / 'public')
    assert (target / 'README.md').read_text() == 'Retained documentation'
    assert not (target / 'examples/private.json').exists()
    assert not (target / 'examples/data/renamed/input.bin').exists()
    assert not (target / '.git').exists()
