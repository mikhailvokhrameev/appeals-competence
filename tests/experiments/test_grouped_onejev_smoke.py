import json
import socket

import yaml


from appeals import cli
from appeals.eval.bootstrap import holm_adjust
from appeals.models.onejev import OneJev
import run_exp1_grouped_onejev_smoke as smoke


def test_grouped_onejev_smoke(tmp_path, monkeypatch, capsys):
    def no_network(*args, **kwargs):
        raise AssertionError('the synthetic route must run without network access')

    monkeypatch.setattr(socket.socket, 'connect', no_network)
    out = tmp_path / 'smoke'
    cfg = yaml.safe_load(smoke.CONFIG.read_text())
    protocol = tmp_path / 'protocol.yaml'
    protocol.write_bytes((cli.REPO_ROOT / cfg['protocol']).read_bytes())
    config = tmp_path / smoke.CONFIG.name
    config.write_text(yaml.safe_dump({**cfg, 'protocol': str(protocol)}))
    monkeypatch.setattr(smoke, 'CONFIG', config)
    assert cli.main(['run', str(smoke.CONFIG), '--stage', 'cycle', '--data', 'synthetic',
                     '--out', str(out)]) == 0
    historical_path = out / 'exp1_grouped_smoke/comparison.json'
    historical_bytes = historical_path.read_bytes()
    assert smoke.main(['freeze', '--out', str(out)]) == 0
    assert historical_path.read_bytes() == historical_bytes
    state = out / '_state/onejev-extension'
    archive = state / 'historical.json'
    original = archive.read_bytes()
    log = out / '_state/locks/holdout_access.log'
    original_access = log.read_bytes()

    aggregate = json.loads(original)
    method = aggregate['predictions']['tfidf_lr']
    cases = {'missing': 'пропуск', 'duplicate': 'дубли', 'foreign': 'чужое обращение',
             'label': 'несовпадение меток', 'group': 'несовпадение групп'}
    for mutation, message in cases.items():
        changed = json.loads(original)
        rows = changed['predictions']['tfidf_lr']
        if mutation == 'missing':
            rows.pop()
        elif mutation == 'duplicate':
            rows.append(rows[0])
        else:
            field, value = {'foreign': ('id', 'foreign'), 'label': ('label', 1 - method[0]['label']),
                            'group': ('group', 'foreign')}[mutation]
            rows[0][field] = value
        archive.write_text(json.dumps(changed))
        assert smoke.main(['holdout', '--out', str(out)]) == 2
        assert message in capsys.readouterr().err
        assert log.read_bytes() == original_access

    archive.write_bytes(original)
    seal_path = state / 'protocol.json'
    seal_bytes = seal_path.read_bytes()
    changed = json.loads(seal_bytes)
    changed['selection']['threshold'] = .123
    seal_path.write_text(json.dumps(changed))
    assert smoke.main(['holdout', '--out', str(out)]) == 2
    assert 'замороженная конфигурация' in capsys.readouterr().err
    assert log.read_bytes() == original_access
    seal_path.write_bytes(seal_bytes)

    protocol_bytes = protocol.read_bytes()
    registry = yaml.safe_load(protocol_bytes)
    registry['statistics']['confirmatory_pairs'].reverse()
    protocol.write_text(yaml.safe_dump(registry))
    assert smoke.main(['holdout', '--out', str(out)]) == 2
    assert 'замороженная конфигурация' in capsys.readouterr().err
    assert log.read_bytes() == original_access
    protocol.write_bytes(protocol_bytes)

    predict = OneJev.predict_proba
    seen = []

    def interrupted(self, texts, meta):
        if len(seen) == 1:
            raise OSError('synthetic interruption')
        seen.extend(texts)
        return predict(self, texts, meta)

    with monkeypatch.context() as patch:
        patch.setattr(OneJev, 'predict_proba', interrupted)
        assert smoke.main(['holdout', '--out', str(out)]) == 2
    access = log.read_bytes()
    assert len(access.splitlines()) == len(original_access.splitlines()) + 1

    def track(self, texts, meta):
        seen.extend(texts)
        return predict(self, texts, meta)

    monkeypatch.setattr(OneJev, 'predict_proba', track)
    assert smoke.main(['holdout', '--out', str(out)]) == 0
    assert log.read_bytes() == access
    assert archive.read_bytes() == original
    historical = json.loads(historical_bytes)
    for name, old in historical['confirmatory_pairs'].items():
        current = aggregate['confirmatory_pairs'][name]
        assert current['holm'] == old['holm']
        assert current['fbeta_difference_ci'] == old['diff_fbeta_ci']
    assert len(seen) == len(set(seen)) == len(method)

    output = out / 'onejev-extension'
    result = json.loads((output / 'metrics.json').read_text())
    assert set(result['methods']) == set(aggregate['predictions']) | {'onejev'}
    assert all(row['metrics']['n'] == len(method) and row['coverage'] == 1
               for row in result['methods'].values())
    for name, count in [('confirmatory_pairs', 8), ('exploratory_pairs', 20),
                        ('additional_exploratory_pairs', 8)]:
        family = result[name]
        assert len(family) == count
        assert {k: v['holm'] for k, v in family.items()} == holm_adjust(
            {k: v['permutation']['pvalue'] for k, v in family.items()}, .05)
        assert all(pair['mcnemar']['pvalue'] is None for pair in family.values())
    tables = (output / 'comparison/exp1-exp3-tables.md').read_text()
    assert '| OneJev |' in tables
    assert tables.count('OneJev /') == 8
    assert (output / 'comparison/exp1-fbeta.png').is_file()
    assert smoke.main(['holdout', '--out', str(out)]) == 2
    assert log.read_bytes() == access
