"""Check the documented launcher and fake example using only the stdlib.

Run from the repository root with the newly installed environment. No model,
external feed or injected inference client is used. Browser import/export is
covered separately by web/studio/history_config_qa.py.
"""
import json
import os
import tempfile
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def main():
    # Authored test inputs only; never fall back to unbundled research data.
    from tests.helpers.synthetic_data import write_inputs
    with tempfile.TemporaryDirectory(prefix='vectraflow-install-') as directory:
        capture, mide = write_inputs(directory)
        environment = dict(os.environ, VECTRAFLOW_W2E_CAPTURE=str(capture), VECTRAFLOW_MIDE_TSV=str(mide))
        verify(environment)


def verify(environment):
    config = Path('examples/pipelines/w2e_filter.json')
    preflight = subprocess.run([sys.executable, '-m', 'vectraflow.pipeline.studio',
                               '--check', str(config)], check=True, capture_output=True, text=True, env=environment)
    assert json.loads(preflight.stdout)['ok']
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    server = subprocess.Popen([sys.executable, '-m', 'vectraflow.pipeline.studio',
                               '--port', str(port)], env=environment)
    base = f'http://127.0.0.1:{port}'
    def request(path, data=None):
        payload = json.dumps(data).encode() if data is not None else None
        with urlopen(Request(base + path, payload, {'Content-Type': 'application/json'}), timeout=10) as response:
            return response.read()
    try:
        # Local service readiness, not scheduler polling.
        deadline = time.monotonic() + 60
        while True:
            try:
                assert b'VectraFlow' in request('/')
                break
            except URLError:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('Studio did not start') from None
                time.sleep(.1)
        assert request('/app.js')
        draft = json.loads(config.read_text())
        receipt = json.loads(request('/api/validate', {'spec': draft}))
        assert receipt['can_run']
        created = json.loads(request('/api/runs', {'validation_id': receipt['validation_id'], 'spec': draft}))
        deadline = time.monotonic() + 60
        while True:
            snapshot = json.loads(request('/api/runs/' + created['run_id']))
            if snapshot['cleanup_complete']:
                break
            if time.monotonic() > deadline:
                raise RuntimeError('Fake example did not finish')
            time.sleep(.1)
        assert snapshot['status'] == 'completed', snapshot['status']
        assert snapshot['counts']['arrivals'] == draft['source']['count']
        assert snapshot['counts']['decisions'] == draft['source']['count']
        assert snapshot['counts']['inference_errors'] == 0
        assert snapshot['provenance']['synthetic_decisions']
        print(json.dumps({'ok': True, 'example': str(config), 'counts': snapshot['counts'],
                          'cleanup_complete': True, 'inference': 'explicit synthetic decisions'}))
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


if __name__ == '__main__':
    main()
