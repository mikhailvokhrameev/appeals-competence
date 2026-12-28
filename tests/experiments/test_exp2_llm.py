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


@pytest.mark.parametrize("answers, expected, reason", [
    (["нет", "нет", "нет"], 0, None),
    (["да", "нет", "нет"], 1 / 3, None),
    (["да", "да", "нет"], 2 / 3, None),
    (["да", "да", "да"], 1, None),
    (["да", "да", "Да или нет"], None, "conflicting"),
    (["да", "да", ""], None, "empty"),
    (["да", "да", "обрыв"], None, "truncated"),
])
def test_direct_and_grouped_votes(tmp_path, answers, expected, reason):
    import sqlite3
    from types import SimpleNamespace

    import collect_exp1_dev_votes as grouped
    from appeals.models.llm.client import vote_share

    class Transport:
        def __init__(self):
            self.answers = iter(answers)

        def create(self, *, model, messages, temperature, max_tokens):
            assert (temperature, max_tokens) == (0.7, 64)
            text = next(self.answers)
            choice = SimpleNamespace(message=SimpleNamespace(content=text),
                                     finish_reason="length" if text == "обрыв" else "stop")
            return SimpleNamespace(choices=[choice])

    messages = [{"role": "user", "content": "Синтетический запрос"}]
    with (tmp_path / "journal").open("w+") as journal:
        client = CurveClient(Transport(), None, journal, 3, 1024)
        assert collect(client, [messages], []) == [expected]
        events = [event for event in read_journal(journal) if event["status"] == "label"]
        assert len(events) == 3
        assert events[-1]["reason"] == reason

    db = sqlite3.connect(":memory:")
    grouped.setup_database(db, ("synthetic",))
    grouped.collect(db, Transport(), None, [grouped.Job("llm_zero", 0, messages)],
                    SimpleNamespace(max_input_bytes=1024, max_attempts=3))
    rows = db.execute("SELECT label, reason FROM attempts ORDER BY vote").fetchall()
    assert len(rows) == 3
    assert rows[-1][1] == reason
    assert vote_share([label for label, _ in rows]) == expected
    db.close()
