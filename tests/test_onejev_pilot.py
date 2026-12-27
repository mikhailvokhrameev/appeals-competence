import json
from collections.abc import Iterator

import pytest

from appeals import cli


class Response:
    status = 200

    def __init__(self, score):
        self.score = score

    def read(self, *args):
        return json.dumps({'answers': {'competence': {'probabilities': {'cb': self.score, 'other': 1 - self.score}}}}).encode()


class Connection:
    scores: Iterator[float] = iter(())
    requests = []

    def __init__(self, host, port, timeout):
        assert host == '127.0.0.1'

    def request(self, method, path, body, headers):
        assert (method, path) == ('POST', '/v1/systemone')
        self.requests.append(json.loads(body))

    def getresponse(self):
        return Response(next(self.scores))

    def close(self):
        pass


def test_onejev_pilot_returns_scores_in_input_order(tmp_path, monkeypatch):
    from appeals.models import onejev
    monkeypatch.setattr(onejev.http.client, 'HTTPConnection', Connection)
    Connection.scores = iter([0.2, 0.8, 0.4])
    Connection.requests = []
    out = tmp_path / 'pilot.json'
    assert cli.main(['onejev-pilot', '--out', str(out), '--model-revision', 'test-model',
                     '--engine-revision', 'test-engine', '--quantization', 'Q4_K_M', '--context-limit', '4096']) == 0
    result = json.loads(out.read_text())
    assert [row['score'] for row in result['cases']] == [0.2, 0.8, 0.4]
    assert result['status'] == 'completed'
    assert len(Connection.requests) == 3
    assert result['model_revision'] == 'test-model'


def test_onejev_pilot_records_backend_failure(tmp_path, monkeypatch):
    from appeals.models import onejev
    class Failed(Connection):
        def getresponse(self):
            raise OSError('backend unavailable')
    monkeypatch.setattr(onejev.http.client, 'HTTPConnection', Failed)
    out = tmp_path / 'pilot.json'
    with pytest.raises(SystemExit) as error:
        cli.main(['onejev-pilot', '--out', str(out), '--model-revision', 'test-model',
                  '--engine-revision', 'test-engine', '--quantization', 'Q4_K_M', '--context-limit', '4096'])
    assert error.value.code == 2
    assert json.loads(out.read_text())['status'] == 'failed'


def test_pilot_rejects_long_inputs_without_network(tmp_path, monkeypatch):
    from appeals.models import onejev
    def forbidden(*args, **kwargs):
        raise AssertionError('network must not be called')
    monkeypatch.setattr(onejev.http.client, 'HTTPConnection', forbidden)
    out = tmp_path / 'pilot.json'
    with pytest.raises(SystemExit):
        cli.main(['onejev-pilot', '--out', str(out), '--model-revision', 'v1',
                  '--engine-revision', 'v2', '--quantization', 'Q4_K_M', '--context-limit', '4096', '--max-chars', '1'])
    assert json.loads(out.read_text())['status'] == 'failed'


def test_pilot_never_overwrites_a_previous_result(tmp_path):
    out = tmp_path / 'pilot.json'
    out.write_text('previous result')
    with pytest.raises(SystemExit):
        cli.main(['onejev-pilot', '--out', str(out), '--model-revision', 'v1',
                  '--engine-revision', 'v2', '--quantization', 'Q4_K_M', '--context-limit', '4096'])
    assert out.read_text() == 'previous result'


def test_pilot_rejects_malformed_scores(tmp_path, monkeypatch):
    from appeals.models import onejev
    Connection.scores = iter([1.2])
    monkeypatch.setattr(onejev.http.client, 'HTTPConnection', Connection)
    out = tmp_path / 'pilot.json'
    with pytest.raises(SystemExit):
        cli.main(['onejev-pilot', '--out', str(out), '--model-revision', 'v1',
                  '--engine-revision', 'v2', '--quantization', 'Q4_K_M', '--context-limit', '4096'])
    assert json.loads(out.read_text())['status'] == 'failed'


@pytest.mark.parametrize("erase_status", [200, 500])
def test_onejev_resets_slot_before_scoring_each_text(erase_status):
    from appeals.models.onejev import OneJev, OneJevError

    requests = []

    class EraseResponse:
        status = erase_status

        def read(self, _limit):
            return b'{"id_slot":0,"n_erased":10}'

    class LocalConnection:
        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1"
            self.port = port

        def request(self, method, path, body, headers):
            requests.append((self.port, method, path))

        def getresponse(self):
            return EraseResponse() if self.port == 18025 else Response(0.7)

        def close(self):
            pass

    model = OneJev(llama_port=18025, connection_factory=LocalConnection)
    if erase_status != 200:
        with pytest.raises(OneJevError, match="cache reset failed"):
            model.predict_proba(["Первое синтетическое обращение."], None)
        assert requests == [(18025, "POST", "/slots/0?action=erase")]
    else:
        scores = model.predict_proba(["Первое синтетическое обращение.", "Второе синтетическое обращение."], None)
        assert scores.tolist() == [0.7, 0.7]
        assert requests == [(18025, "POST", "/slots/0?action=erase"), (8000, "POST", "/v1/systemone")] * 2
