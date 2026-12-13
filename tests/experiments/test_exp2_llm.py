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
