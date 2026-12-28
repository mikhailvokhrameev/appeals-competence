import dataclasses
import math
from types import SimpleNamespace

import pytest

from appeals.config import ConfigError
from appeals.models.llm import FakeLLM, LLMClient, LLMConfigError, LLMReply, LLMUnavailableError, parse_yes_no

MSGS = [{"role": "user", "content": "q"}]


class StatusError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status_code = status


def response(text="да", top=None, tin=7, tout=1):
    logprobs = None
    if top is not None:
        content = [SimpleNamespace(top_logprobs=[SimpleNamespace(token=t, logprob=lp) for t, lp in top])]
        logprobs = SimpleNamespace(content=content)
    message = SimpleNamespace(content=text)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, logprobs=logprobs, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=tin, completion_tokens=tout),
    )


class Transport:
    """Заглушка `client.chat.completions`: очередь ответов/исключений, потом — последний."""

    def __init__(self, *items):
        self.items = list(items) or [response()]
        self.calls = 0
        self.kwargs = []

    def create(self, **kwargs):
        self.calls += 1
        self.kwargs.append(kwargs)
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def llm_settings(settings):
    return dataclasses.replace(settings, llm_base_url="http://x", llm_api_key="k", llm_model="m")


def make(llm_settings, tmp_path, transport, **kw):
    kw.setdefault("backoff", 0)
    return LLMClient(llm_settings, cache_path=tmp_path / "c.sqlite", transport=transport, synthetic_transport=True, **kw)


def test_cache_hit_skips_second_call(llm_settings, tmp_path):
    t = Transport()
    c = make(llm_settings, tmp_path, t)
    first = c.complete(MSGS, temperature=0)
    second = c.complete(MSGS, temperature=0)
    assert t.calls == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.text == first.text and second.tokens_in == 7 and second.tokens_out == 1
    assert second.seconds == first.seconds


def test_cache_preserves_missing_usage_and_measured_zero(llm_settings, tmp_path):
    transport = Transport(response(tin=None, tout=0))
    client = make(llm_settings, tmp_path, transport)
    first = client.complete(MSGS, temperature=0)
    cached = client.complete(MSGS, temperature=0)
    assert cached.cached and transport.calls == 1
    for reply in (first, cached):
        assert reply.prompt_tokens is None
        assert reply.completion_tokens == 0
        assert reply.tokens_in == reply.tokens_out == 0


def test_cache_persists_between_clients(llm_settings, tmp_path):
    make(llm_settings, tmp_path, Transport()).complete(MSGS, temperature=0)
    t = Transport()
    assert make(llm_settings, tmp_path, t).complete(MSGS, temperature=0).cached
    assert t.calls == 0


@pytest.mark.parametrize(
    "a,b",
    [
        ({"run": 0}, {"run": 1}),
        ({"temperature": 0}, {"temperature": 0.7}),
        ({"logprobs": True}, {"logprobs": False}),
    ],
)
def test_key_parts_make_new_call(llm_settings, tmp_path, a, b):
    t = Transport()
    c = make(llm_settings, tmp_path, t)
    c.complete(MSGS, **{"temperature": 0, **a})
    c.complete(MSGS, **{"temperature": 0, **b})
    assert t.calls == 2


def test_retries_then_fails(llm_settings, tmp_path):
    t = Transport(StatusError(500))
    r = make(llm_settings, tmp_path, t, max_retries=2).complete(MSGS, temperature=0)
    assert r.failed and r.text is None and r.p_yes is None and t.calls == 3
    assert r.network_attempts == 3 and r.seconds >= 0


def test_retries_on_timeout_and_429_then_succeeds(llm_settings, tmp_path):
    t = Transport(TimeoutError(), StatusError(429), response("нет"))
    r = make(llm_settings, tmp_path, t).complete(MSGS, temperature=0)
    assert not r.failed and r.text == "нет" and t.calls == 3
    assert r.network_attempts == 3


def test_failed_reply_not_cached(llm_settings, tmp_path):
    t = Transport(StatusError(500), response("да"))
    c = make(llm_settings, tmp_path, t, max_retries=0)
    assert c.complete(MSGS, temperature=0).failed
    r = c.complete(MSGS, temperature=0)
    assert not r.failed and not r.cached and r.text == "да"


def test_other_4xx_fails_without_retry(llm_settings, tmp_path):
    t = Transport(StatusError(400))
    r = make(llm_settings, tmp_path, t, max_retries=3).complete(MSGS, temperature=0)
    assert r.failed and t.calls == 1


@pytest.mark.parametrize("status", [401, 403, 404])
def test_config_errors_raise(llm_settings, tmp_path, status):
    t = Transport(StatusError(status))
    with pytest.raises(LLMConfigError):
        make(llm_settings, tmp_path, t).complete(MSGS, temperature=0)
    assert t.calls == 1


def test_missing_settings_raise_config_error(settings, tmp_path):
    with pytest.raises(ConfigError):
        LLMClient(settings, cache_path=tmp_path / "c.sqlite", transport=Transport())


def test_p_yes_from_top_logprobs(llm_settings, tmp_path):
    top = [("Да", math.log(0.6)), ("да", math.log(0.1)), ("Нет", math.log(0.2)), ("прочее", math.log(0.1))]
    t = Transport(response("Да", top=top))
    r = make(llm_settings, tmp_path, t).complete(MSGS, temperature=0)
    assert r.p_yes is None
    assert t.kwargs[0]["logprobs"] is True and t.kwargs[0]["model"] == "m"


def test_p_yes_none_without_logprobs(llm_settings, tmp_path):
    t = Transport(response("да"))
    assert make(llm_settings, tmp_path, t).complete(MSGS, temperature=0).p_yes is None
    t2 = Transport(response("да", top=[("x", -1.0)]))
    assert make(llm_settings, tmp_path, t2).complete(MSGS, temperature=0).p_yes is None


def test_logprobs_false_not_requested(llm_settings, tmp_path):
    t = Transport()
    r = make(llm_settings, tmp_path, t).complete(MSGS, temperature=0, logprobs=False)
    assert "logprobs" not in t.kwargs[0] and r.p_yes is None


def test_supports_logprobs_probe_single_call(llm_settings, tmp_path):
    t = Transport(response("да", top=[("да", -0.1), ("нет", -2.0)]))
    c = make(llm_settings, tmp_path, t)
    assert not c.supports_logprobs() and not c.supports_logprobs()
    assert t.calls == 1
    assert not make(llm_settings, tmp_path / "other", Transport()).supports_logprobs()


@pytest.mark.parametrize(
    "text,exp",
    [("Да", 1), ("нет.", 0), ("НЕ ЦБ", 0), ("ЦБ", 1), ("", None), ("возможно", None), (None, None)],
)
def test_parse_yes_no(text, exp):
    assert parse_yes_no(text) == exp


def test_fake_rule_and_counters():
    f = FakeLLM(not_cb_words=["погода"])
    yes = f.complete([{"role": "system", "content": "погода"}, {"role": "user", "content": "кредит"}], temperature=0)
    no = f.complete([{"role": "user", "content": "хорошая погода"}], temperature=0)
    assert (yes.text, yes.p_yes, no.text, no.p_yes) == ("да", 0.9, "нет", 0.1)
    assert f.calls == 2 and len(f.seen) == 2 and f.seen[1][0]["content"] == "хорошая погода"
    assert not yes.failed and not yes.cached


def test_fake_logprobs_off_and_probe():
    f = FakeLLM(logprobs=False)
    assert f.complete(MSGS, temperature=0).p_yes is None and not f.supports_logprobs()
    assert FakeLLM().supports_logprobs()
    assert FakeLLM().complete(MSGS, temperature=0, logprobs=False).p_yes is None


def test_fake_fail_every_and_script():
    f = FakeLLM(fail_every=2)
    assert [f.complete(MSGS, temperature=0).failed for _ in range(4)] == [False, True, False, True]
    s = FakeLLM(script=[["нет", "да"], "нет"])
    assert [s.complete(MSGS, temperature=0).text for _ in range(4)] == ["нет", "да", "нет", "да"]


def test_reply_defaults():
    r = LLMReply(text="да", p_yes=None, tokens_in=1, tokens_out=1, failed=False)
    assert r.cached is False and r.seconds == 0.0


def test_cache_key_ignores_int_float_and_dict_order(llm_settings, tmp_path):
    t = Transport()
    c = make(llm_settings, tmp_path, t)
    c.complete([{"role": "user", "content": "q"}], temperature=0)
    reply = c.complete([{"content": "q", "role": "user"}], temperature=0.0)
    assert t.calls == 1 and reply.cached


def test_supports_logprobs_raises_when_probe_fails(llm_settings, tmp_path):
    c = make(llm_settings, tmp_path, Transport(StatusError(500)), max_retries=1)
    with pytest.raises(LLMUnavailableError):
        c.supports_logprobs()


@pytest.mark.parametrize(
    "text,exp",
    [
        ("Да или нет", None),
        ("Ответ: да", 1),
        ("да, относится", 1),
        ("**Да**", 1),
        ("Ответ: нет.", 0),
        ("Ответ — не ЦБ", 0),
        ("не относится к ЦБ", None),  # «ЦБ» после отрицания не считается ответом «да»
        ("данных мало", None),
    ],
)
def test_parse_yes_no_finds_answer_in_short_reply(text, exp):
    assert parse_yes_no(text) == exp


def test_top_logprobs_and_max_tokens_sent(llm_settings, tmp_path):
    t = Transport()
    make(llm_settings, tmp_path, t).complete(MSGS, temperature=0)
    assert t.kwargs[0]["top_logprobs"] == 5 and t.kwargs[0]["max_tokens"] == 16
    make(llm_settings, tmp_path / "b", t).complete(MSGS, temperature=0, max_tokens=4)
    assert t.kwargs[1]["max_tokens"] == 4


def test_max_tokens_in_cache_key(llm_settings, tmp_path):
    t = Transport()
    c = make(llm_settings, tmp_path, t)
    c.complete(MSGS, temperature=0, max_tokens=8)
    c.complete(MSGS, temperature=0, max_tokens=16)
    assert t.calls == 2


def test_endpoint_host_in_cache_key(llm_settings, tmp_path):
    make(llm_settings, tmp_path, Transport()).complete(MSGS, temperature=0)
    other = dataclasses.replace(llm_settings, llm_base_url="http://y/v1")
    t = Transport()
    assert not make(other, tmp_path, t).complete(MSGS, temperature=0).cached
    assert t.calls == 1


def test_probe_rejected_with_4xx_means_no_logprobs(llm_settings, tmp_path):
    t = Transport(StatusError(400))
    assert make(llm_settings, tmp_path, t, max_retries=3).supports_logprobs() is False
    assert t.calls == 1


class Sleeps(list):
    def __call__(self, seconds):
        self.append(seconds)


def test_backoff_schedule(llm_settings, tmp_path):
    sleeps = Sleeps()
    t = Transport(StatusError(500))
    r = make(llm_settings, tmp_path, t, backoff=2.0, sleep=sleeps).complete(MSGS, temperature=0)
    assert r.failed and t.calls == 5 and sleeps == [2.0, 4.0, 8.0, 16.0]


def _throttled(retry_after):
    exc = StatusError(429)
    exc.response = SimpleNamespace(headers={"retry-after": retry_after})
    return exc


def test_retry_after_honoured_and_capped(llm_settings, tmp_path):
    sleeps = Sleeps()
    t = Transport(_throttled("7"), _throttled("100000"), _throttled("не число"), response("да"))
    r = make(llm_settings, tmp_path, t, backoff=2.0, sleep=sleeps).complete(MSGS, temperature=0)
    assert not r.failed and sleeps == [7.0, 120.0, 8.0]


def test_cache_opened_with_long_lock_timeout(llm_settings, tmp_path, monkeypatch):
    import sqlite3

    from appeals.models.llm import client as client_module

    seen = {}
    real = sqlite3.connect

    def connect(path, **kw):
        seen.update(kw)
        return real(path, **kw)

    monkeypatch.setattr(client_module.sqlite3, "connect", connect)
    make(llm_settings, tmp_path, Transport())
    assert seen.get("timeout") == 60


def test_fake_accepts_max_tokens():
    assert FakeLLM().complete(MSGS, temperature=0, max_tokens=4).text == "да"


def test_rejected_probe_cached_across_clients(llm_settings, tmp_path):
    first = Transport(StatusError(400))
    assert make(llm_settings, tmp_path, first).supports_logprobs() is False
    recovered = Transport(response('да', top=[('да', -.1)]))
    assert make(llm_settings, tmp_path, recovered).supports_logprobs() is False
    assert recovered.calls == 0


def test_parser_version_invalidates_reply_cache(llm_settings, tmp_path, monkeypatch):
    from appeals.models.llm import client

    make(llm_settings, tmp_path, Transport()).complete(MSGS, temperature=0)
    monkeypatch.setattr(client, 'PARSE_VERSION', client.PARSE_VERSION + 1)
    t = Transport()
    assert not make(llm_settings, tmp_path, t).complete(MSGS, temperature=0).cached


def test_retry_wait_is_charged(llm_settings, tmp_path):
    t = Transport(StatusError(500), response("да"))
    c = make(llm_settings, tmp_path, t, backoff=2, sleep=lambda _: None)
    r = c.complete(MSGS, temperature=0)
    assert r.network_attempts == 2 and r.retry_wait_seconds == 2
    cached = c.complete(MSGS, temperature=0)
    assert cached.cached and cached.network_attempts == 0 and cached.retry_wait_seconds == 0


def test_truncated_answer_is_uncached_refusal(llm_settings, tmp_path):
    truncated = response("да", tin=10, tout=4)
    truncated.choices[0].finish_reason = "length"
    c = make(llm_settings, tmp_path, Transport(truncated, response()))
    r = c.complete(MSGS, temperature=0)
    assert r.failed and r.p_yes is None
    assert (r.tokens_in, r.tokens_out, r.network_attempts) == (10, 4, 1)
    assert r.seconds >= 0
    assert not c.complete(MSGS, temperature=0).cached


def test_retry_then_malformed_keeps_accounting(llm_settings, tmp_path):
    malformed = SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=8, completion_tokens=2))
    c = make(llm_settings, tmp_path, Transport(StatusError(500), malformed, response()), backoff=2, sleep=lambda _: None)
    from appeals.models.llm.prompting import LLMPrompt
    m = LLMPrompt(c, "experiments/prompts/classify_v1.md", scoring_mode="votes")
    assert math.isnan(m.score("synthetic"))
    assert m.cost.network_attempts == 4 and m.cost.retry_wait_seconds == 2
    assert m.cost.failures == 1 and m.cost.tokens_in == 22 and m.cost.tokens_out == 4
    assert m.vote_failures == {"no_response": 1}


@pytest.mark.parametrize("terminal", [StatusError(401), ValueError("unexpected")])
def test_retry_then_terminal_exception_keeps_accounting(llm_settings, tmp_path, terminal):
    c = make(llm_settings, tmp_path, Transport(StatusError(500), terminal), backoff=2, sleep=lambda _: None)
    from appeals.models.llm.prompting import LLMPrompt
    m = LLMPrompt(c, "experiments/prompts/classify_v1.md", scoring_mode="votes")
    with pytest.raises((LLMConfigError, ValueError)):
        m.score("synthetic")
    assert m.cost.network_attempts == 2 and m.cost.retry_wait_seconds == 2
    assert m.cost.failures == 1 and m.cost.llm_calls == 1 and m.cost.seconds >= 0


def test_retry_then_unexpected_parse_error_keeps_accounting(llm_settings, tmp_path):
    class Malformed:
        usage = SimpleNamespace(prompt_tokens=9, completion_tokens=3)
        @property
        def choices(self):
            raise ValueError("malformed transport response")
    c = make(llm_settings, tmp_path, Transport(StatusError(500), Malformed()), backoff=2, sleep=lambda _: None)
    from appeals.models.llm.prompting import LLMPrompt
    m = LLMPrompt(c, "experiments/prompts/classify_v1.md", scoring_mode="votes")
    with pytest.raises(ValueError):
        m.score("synthetic")
    assert m.cost.network_attempts == 2 and m.cost.retry_wait_seconds == 2
    assert m.cost.tokens_in == 9 and m.cost.tokens_out == 3 and m.cost.failures == 1


@pytest.mark.parametrize("fail_on", ["write", "commit"])
def test_cache_write_failure_keeps_successful_network_cost(llm_settings, tmp_path, fail_on):
    import sqlite3
    from appeals.models.llm.prompting import LLMPrompt
    c = make(llm_settings, tmp_path, Transport(response(tin=11, tout=3)))
    db = c._db
    class BrokenCache:
        def execute(self, sql, *args):
            if sql.startswith("INSERT") and fail_on == "write":
                raise sqlite3.OperationalError("cache write failed")
            return db.execute(sql, *args)
        def commit(self):
            if fail_on == "commit":
                raise sqlite3.OperationalError("cache commit failed")
            return db.commit()
    c._db = BrokenCache()
    m = LLMPrompt(c, "experiments/prompts/classify_v1.md", scoring_mode="votes")
    with pytest.raises(sqlite3.OperationalError):
        m.score("synthetic")
    assert m.cost.network_attempts == 1 and m.cost.llm_calls == 1
    assert m.cost.tokens_in == 11 and m.cost.tokens_out == 3
    assert m.cost.seconds >= 0 and m.cost.cache_hits == 0
