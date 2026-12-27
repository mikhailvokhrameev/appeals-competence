import json

import pytest

from run_exp1_llm_exploratory import SyntheticCompletions, build_prompt
from run_exp2_llm import CurveClient, collect, read_journal


def test_resume_preserves_completed_votes_and_does_not_repeat_failed_attempt(tmp_path):
    class InterruptedCompletions(SyntheticCompletions):
        def create(self, **kwargs):
            if self.interrupted:
                raise TimeoutError
            self.interrupted = True
            return super().create(**kwargs)

        interrupted = False

    completions = InterruptedCompletions()
    prompt = build_prompt(completions)
    messages = [prompt._messages('ЖКХ'), prompt._messages('Банковская комиссия')]
    path = tmp_path / 'attempts.jsonl'

    with path.open('w') as journal:
        client = CurveClient(completions, None, journal, 6, 12_288)
        with pytest.raises(TimeoutError):
            collect(client, messages, [])

    with path.open('a+') as journal:
        journal.write('{"status":"label"')
        journal.flush()
        client = CurveClient(SyntheticCompletions(), None, journal, 6, 12_288)
        assert collect(client, messages, read_journal(journal)) == [None, 1]

    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [event['slot'] for event in events if event['status'] == 'started'] == [
        [position, vote] for position in range(2) for vote in range(3)
    ]


def test_baseline_checkpoint_reloads_and_rejects_changed_validation_order(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    import run_exp2_llm as runner

    base = dict(zip(runner.KEYS, (0, 0, 'all', 4, 2), strict=True))
    val = pd.DataFrame(index=['synthetic-a', 'synthetic-b'])
    parts = [(base, None, val, None)]
    baseline = {'curves': {'all_cb': []}}
    key = tuple(base.values())
    monkeypatch.setattr(runner, 'baseline_predictions',
                        lambda *args: {key: {'all_cb': np.array([1, 0])}})
    runner.restore_baseline(tmp_path, baseline, parts, None, 'fixture')

    def unexpected_fit(*args):
        pytest.fail('checkpoint should avoid recomputing baseline predictions')

    monkeypatch.setattr(runner, 'baseline_predictions', unexpected_fit)
    loaded = runner.restore_baseline(tmp_path, baseline, parts, None, 'fixture')
    assert loaded[key]['all_cb'].tolist() == [1, 0]
    with pytest.raises(ValueError, match='identity mismatch'):
        runner.restore_baseline(tmp_path, baseline, [(base, None, val.iloc[::-1], None)], None, 'fixture')
