"""Per-request checkpoints for synthetic nested comparisons."""
import hashlib
import json
import sqlite3
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from appeals.models.llm.client import FakeLLM, LLMReply
from appeals.models.onejev import system_one_request


def digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


class RequestCache:
    def __init__(self, directory: Path, profile: str):
        self.path = directory / "nested-requests.sqlite"
        self.profile = profile

    def __enter__(self):
        self.db = sqlite3.connect(self.path, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, value TEXT, checksum TEXT);
            CREATE TABLE IF NOT EXISTS access (
                id INTEGER PRIMARY KEY, profile TEXT, key TEXT, status TEXT, backend TEXT,
                seconds REAL, prompt_tokens INTEGER, completion_tokens INTEGER,
                created TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)
        return self

    def __exit__(self, *exc):
        self.db.close()

    def totals(self, backend):
        attempts, hits, seconds, prompt, completion = self.db.execute("""
            SELECT count(*) FILTER (WHERE status != 'hit'), count(*) FILTER (WHERE status = 'hit'),
                   sum(seconds), count(prompt_tokens), count(completion_tokens)
            FROM access WHERE profile=? AND backend=?
        """, (self.profile, backend)).fetchone()
        return dict(attempts=attempts, cache_hits=hits, seconds=seconds,
                    calls_with_prompt_tokens=prompt, calls_with_completion_tokens=completion)

    def fetch(self, identity, request, *, encode=lambda value: value):
        key = digest([self.profile, identity])
        row = self.db.execute("SELECT value,checksum FROM replies WHERE key=?", (key,)).fetchone()
        if row:
            if row[1] != digest([key, row[0]]):
                raise ValueError("повреждён ответ в кэше")
            self.db.execute("INSERT INTO access(profile,key,backend,status) VALUES (?,?,?,'hit')",
                            (self.profile, key, identity[0]))
            return json.loads(row[0]), True
        attempt = self.db.execute("INSERT INTO access(profile,key,backend,status) VALUES (?,?,?,'attempt')",
                                  (self.profile, key, identity[0])).lastrowid
        started = perf_counter()
        try:
            value = encode(request())
            raw = json.dumps(value, allow_nan=False)
            tokens = (None, None)
            if isinstance(value, dict):
                tokens = value.get("prompt_tokens"), value.get("completion_tokens")
            self.db.execute("BEGIN IMMEDIATE")
            if not isinstance(value, dict) or not value.get("failed"):
                self.db.execute("INSERT OR IGNORE INTO replies VALUES (?,?,?)", (key, raw, digest([key, raw])))
            self.db.execute("UPDATE access SET status='done',seconds=?,prompt_tokens=?,completion_tokens=? WHERE id=?",
                            (perf_counter() - started, *tokens, attempt))
            self.db.commit()
        except BaseException:
            self.db.rollback()
            self.db.execute("UPDATE access SET status='interrupted',seconds=? WHERE id=?",
                            (perf_counter() - started, attempt))
            raise
        return value, False


def onejev_key(variant, text):
    question, order = variant.split("/")
    return ["OneJev", variant, system_one_request(text, question, order)]


def vote_key(messages, temperature, run, logprobs, max_tokens):
    return ["FakeLLM", messages, temperature, run, logprobs, max_tokens]


class CachedVotes(FakeLLM):
    def __init__(self, cache: RequestCache):
        super().__init__()
        self.cache = cache

    def complete(self, messages, *, temperature, run=0, logprobs=True, max_tokens=64):
        from appeals.experiments.budget import check_request_context

        key = vote_key(messages, temperature, run, logprobs, max_tokens)

        def ask():
            started = perf_counter()
            reply = super(CachedVotes, self).complete(
                messages, temperature=temperature, run=run, logprobs=logprobs, max_tokens=max_tokens
            )
            return replace(reply, seconds=perf_counter() - started)

        value, hit = self.cache.fetch(key, ask, encode=asdict)
        if hit:
            check_request_context(messages, max_tokens)
        return replace(LLMReply(**value), cached=hit)
