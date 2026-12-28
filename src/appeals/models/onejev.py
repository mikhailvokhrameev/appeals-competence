"""OneJev System One client for a local, explicitly started pilot server."""
from __future__ import annotations

import http.client
import json
import math
import time

import numpy as np

from appeals.models.base import CostLog

QUESTION = 'Относится ли рассмотрение обращения к компетенции Банка России?'
CRITERIA = {'cb': 'Да, относится к компетенции Банка России', 'other': 'Нет, не относится'}


QUESTIONS = {
    'original-v1': QUESTION,
    'revised-v1': (
        'Есть ли в обращении хотя бы один вопрос, относящийся к компетенции Банка России? '
        'Учитывайте смешанные обращения и случаи, когда Банк России может направить '
        'обращение финансовой организации для рассмотрения.'
    ),
}
ANSWER_VERSION = 'v1'
ANSWER_ORDERS = {'cb_first': ('cb', 'other'), 'cb_last': ('other', 'cb')}


def choice_definition(question_version: str, order: str) -> dict:
    if question_version not in QUESTIONS or order not in ANSWER_ORDERS:
        raise ValueError('unknown OneJev question or answer order')
    return {
        'type': 'choice',
        'instructions': QUESTIONS[question_version],
        'criteria': {label: CRITERIA[label] for label in ANSWER_ORDERS[order]},
    }


def variant_definition(question_version: str, order: str) -> dict:
    choice = choice_definition(question_version, order)
    return {
        'question': choice['instructions'],
        'criteria': choice['criteria'],
        'question_version': question_version,
        'answer_version': ANSWER_VERSION,
        'position_classes': list(choice['criteria']),
    }


def system_one_request(text: str, question_version: str = 'original-v1', order: str = 'cb_first') -> dict:
    return {'state': {'appeal': text}, 'questions': {'competence': choice_definition(question_version, order)}}


class OneJevError(RuntimeError):
    """The local server failed or returned an invalid response."""


class OneJev:
    name = 'onejev'

    def __init__(self, port: int = 8000, timeout: float = 120, max_chars: int = 4096, *,
                 llama_port: int | None = None, connection_factory=None,
                 question_version: str = 'original-v1', order: str = 'cb_first'):
        if (not 1 <= port <= 65535 or timeout <= 0 or max_chars <= 0
                or llama_port is not None and (llama_port == port or not 1 <= llama_port <= 65535)):
            raise ValueError('invalid OneJev local connection or input limit')
        choice_definition(question_version, order)
        self.question_version, self.order = question_version, order
        self.port, self.timeout, self.max_chars = port, timeout, max_chars
        self.llama_port = llama_port
        self.cost = CostLog()
        self.connection_factory = connection_factory or http.client.HTTPConnection

    def fit(self, texts, labels, meta):
        return self

    def frozen_state(self):
        state = variant_definition(self.question_version, self.order)
        state.update(max_chars=self.max_chars, overflow='reject', score='choice.cb')
        if self.llama_port is not None:
            state['cache_reset'] = 'llama.cpp slot 0 before each appeal'
        return state

    def _reset_slot(self):
        connection = self.connection_factory('127.0.0.1', self.llama_port, timeout=self.timeout)
        try:
            self.cost.network_attempts += 1
            connection.request('POST', '/slots/0?action=erase', b'{}', {'Content-Type': 'application/json'})
            response = connection.getresponse()
            raw = response.read(1048577)
            if response.status != 200 or len(raw) > 1048576 or json.loads(raw)['id_slot'] != 0:
                raise OneJevError('llama.cpp prompt cache reset failed')
        finally:
            connection.close()

    def predict_proba(self, texts, meta):
        scores = []
        for text in texts:
            if not isinstance(text, str) or len(text) > self.max_chars:
                raise OneJevError('input exceeds character limit or is not text')
            payload = system_one_request(text, self.question_version, self.order)
            connection = self.connection_factory('127.0.0.1', self.port, timeout=self.timeout)
            started = time.monotonic()
            try:
                if self.llama_port is not None:
                    self._reset_slot()
                self.cost.llm_calls += 1
                self.cost.network_attempts += 1
                connection.request('POST', '/v1/systemone', json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                                   {'Content-Type': 'application/json'})
                response = connection.getresponse()
                raw = response.read(1048577)
                if response.status != 200 or len(raw) > 1048576:
                    raise OneJevError('local backend returned an error or oversized response')
                values = json.loads(raw)['answers']['competence']['probabilities']
                if (not isinstance(values, dict) or set(values) != set(CRITERIA)
                        or any(type(value) not in (int, float) for value in values.values())):
                    raise OneJevError('invalid choice classes or scores')
                cb, other = values['cb'], values['other']
                if not all(0 <= x <= 1 for x in (cb, other)) or not math.isclose(cb + other, 1, abs_tol=1e-3):
                    raise OneJevError('invalid choice probabilities')
                scores.append(cb)
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as err:
                self.cost.failures += 1
                raise OneJevError('local backend unavailable or invalid response') from err
            except OneJevError:
                self.cost.failures += 1
                raise
            finally:
                self.cost.seconds += time.monotonic() - started
                connection.close()
        return np.asarray(scores, dtype=float)


class _SyntheticResponse:
    status = 200

    def read(self, limit):
        return json.dumps({'answers': {'competence': {'probabilities': {'cb': .7, 'other': .3}}}}).encode()


class _SyntheticConnection:
    def __init__(self, host, port, timeout):
        pass

    def request(self, *args):
        pass

    def getresponse(self):
        return _SyntheticResponse()

    def close(self):
        pass


def synthetic_onejev(settings, question_version: str = 'original-v1', order: str = 'cb_first'):
    """Provide only a fake backend until a real dev run is separately admitted."""
    if not settings.fake_backends:
        raise ValueError('OneJev comparison requires synthetic fake backends')
    return OneJev(connection_factory=_SyntheticConnection, question_version=question_version, order=order)
