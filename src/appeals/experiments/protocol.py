"""Private frozen protocols and crash-safe holdout leases (POSIX local storage).

Pickles are trusted private state only; never load artifacts from an untrusted source.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import importlib.metadata
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

VERSION = 1
GROUPED_RESERVATION_NAME = 'exp1-grouped'


def grouped_holdout_reserved(lock_dir, data_hash, split_hash) -> bool:
    directory = (Path(lock_dir) / 'reservations' / GROUPED_RESERVATION_NAME /
                 digest([data_hash, split_hash]))
    return any((directory / name).exists() for name in ('reservation.json', 'access.jsonl'))


class ProtocolError(RuntimeError):
    """Frozen state is stale, absent, or already in use."""


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     default=str, separators=(',', ':')).encode()).hexdigest()


def artifact_identity(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise ProtocolError('local immutable model artifact required; repeat dev')
    files = [path] if path.is_file() else sorted(p for p in path.rglob('*') if p.is_file())
    if not files:
        raise ProtocolError('empty model artifact')
    manifest = {}
    for item in files:
        h = hashlib.sha256()
        with item.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(chunk)
        manifest[str(item.relative_to(path) if path.is_dir() else item.name)] = h.hexdigest()
    return {'fingerprint': digest(manifest), 'files': manifest}


def _artifact_metadata(path: Path) -> tuple:
    entries = [path]
    if path.is_dir():
        entries.extend(sorted(item for item in path.rglob('*') if item.is_file()))
    snapshot = []
    for item in entries:
        stat = item.stat()
        snapshot.append((item, stat.st_dev, stat.st_ino, stat.st_mode, stat.st_size,
                         stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(snapshot)


@lru_cache(maxsize=32)
def _verified_embedder_fingerprint(path: Path, snapshot: tuple) -> str:
    fingerprint = artifact_identity(path)['fingerprint']
    if _artifact_metadata(path) != snapshot:
        raise ProtocolError('embedder artifact changed during fingerprint verification')
    return fingerprint


def embedder_fingerprint(path: Path) -> str:
    """Reuse a full verification while the local immutable artifact is unchanged."""
    path = Path(path).absolute()
    try:
        return _verified_embedder_fingerprint(path, _artifact_metadata(path))
    except FileNotFoundError as exc:
        raise ProtocolError('local immutable model artifact required; repeat dev') from exc


def runtime_identity() -> dict:
    root = Path(__file__).resolve().parents[1]
    sources = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(root.rglob('*.py'))}
    dependencies = {}
    for name in ('numpy', 'pandas', 'scikit-learn', 'scipy', 'openai', 'sentence-transformers', 'torch', 'transformers', 'joblib', 'cloudpickle'):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None
    return {'code': digest(sources), 'dependencies': dependencies,
            'python': __import__('sys').version, 'platform': __import__('sys').platform}


def freeze_protocol(config, selection_results, artifact_fingerprints) -> dict:
    private = {'version': VERSION, 'config': copy.deepcopy(config),
               'selection': copy.deepcopy(selection_results), 'artifacts': copy.deepcopy(artifact_fingerprints),
               'runtime': runtime_identity()}
    return {**private, 'protocol_hash': digest(private)}


def public_protocol(protocol: dict) -> dict:
    return {'protocol_version': VERSION, 'protocol_hash': protocol['protocol_hash'],
            'runtime_fingerprint': digest(protocol['runtime']),
            'artifact_fingerprint': digest(protocol['artifacts'])}


def atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_json(path: Path, content: dict) -> None:
    atomic_bytes(path, json.dumps(content, sort_keys=True, ensure_ascii=False, default=str).encode())


@dataclass
class Reservation:
    directory: Path
    state: dict
    stream: BinaryIO
    resumed: bool

    def finish(self, status: str) -> None:
        if self.stream.closed:
            return
        self.state['status'] = status
        atomic_json(self.directory / 'reservation.json', self.state)
        fcntl.flock(self.stream, fcntl.LOCK_UN)
        self.stream.close()


def reserve_holdout(protocol_hash, data_hash, split_hash, lock_dir, *, force=False, recover_saved=False) -> Reservation:
    directory = Path(lock_dir) / digest([data_hash, split_hash])
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    stream = (directory / 'lease').open('a+b')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise ProtocolError('holdout reservation is active') from None
    path = directory / 'reservation.json'
    try:
        state = json.loads(path.read_text()) if path.exists() else {}
        resumable_statuses = {'started', 'predicted', 'failed'} | ({'predictions_saved'} if recover_saved else set())
        resume_current = bool(state and state.get('protocol_hash') == protocol_hash and
                              state.get('status') in resumable_statuses)
        if state and force and not resume_current:
            archive = directory / ('override-' + __import__('uuid').uuid4().hex)
            archive.mkdir(mode=0o700)
            for item in ('reservation.json', 'scores.json', 'three_way_holdout.json'):
                if (directory / item).exists():
                    (directory / item).replace(archive / item)
            state = {}
        if state and (state.get('protocol_hash') != protocol_hash or state.get('status') == 'results_written' or
                      state.get('status') == 'predictions_saved' and not recover_saved):
            raise ProtocolError('holdout already opened; changed protocol requires --force')
        resumed = bool(state)
        state = {**state, 'protocol_hash': protocol_hash, 'data_hash': data_hash, 'split_hash': split_hash,
                 'status': 'started', 'attempts': state.get('attempts', 0) + 1,
                 'forced': bool(state.get('forced', False) if resumed else force),
                 'recovery_only': bool(state.get('recovery_only') or
                                       recover_saved and state.get('status') == 'predictions_saved')}
        atomic_json(path, state)
        with (directory / 'access.jsonl').open('a', encoding='utf-8') as log:
            log.write(json.dumps(state) + '\n')
            log.flush()
            os.fsync(log.fileno())
        return Reservation(directory, state, stream, resumed)
    except BaseException:
        stream.close()
        raise


def snapshot_model(method) -> bytes:
    """Strip runtime connections and closures before serializing trained parameters."""
    import cloudpickle
    from appeals.models.llm.client import LLMClient
    from appeals.models.embeddings import Embedder
    from appeals.config import Settings
    memo = {}

    def clone(obj):
        if id(obj) in memo:
            return memo[id(obj)]
        if isinstance(obj, Settings):
            return None
        if isinstance(obj, LLMClient):
            return {'__runtime_llm__': True}
        if isinstance(obj, Embedder):
            result = copy.copy(obj)
            result.backend = None
            memo[id(obj)] = result
            return result
        if hasattr(obj, '__dict__') and type(obj).__module__.startswith('appeals.models'):
            result = copy.copy(obj)
            memo[id(obj)] = result
            for key, value in vars(obj).items():
                setattr(result, key, None if key.endswith('_factory') or key == '_factories' else clone(value))
            return result
        if isinstance(obj, dict):
            return {k: clone(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clone(v) for v in obj]
        return obj
    return cloudpickle.dumps(clone(method))


def restore_model(blob: bytes, settings):
    import cloudpickle
    from appeals.models.llm.client import LLMClient
    from appeals.models.embeddings import Embedder
    method = cloudpickle.loads(blob)
    def reconnect(obj):
        if isinstance(obj, dict) and obj == {'__runtime_llm__': True}:
            return LLMClient(settings, settings.cache_dir / 'llm' / 'cache.sqlite')
        if isinstance(obj, Embedder):
            obj.cache_dir = settings.cache_dir / 'embeddings'
            return obj
        if hasattr(obj, '__dict__') and type(obj).__module__.startswith('appeals.models'):
            for key, value in vars(obj).items():
                setattr(obj, key, reconnect(value))
        return obj
    return reconnect(method)


def comparison_protocol(context):
    """Fully executable comparison contract sealed before any holdout access."""
    from appeals.experiments.exp1 import CONFIRMATORY_PAIRS
    declared = context.get('declared_protocol', {})
    stats = declared.get('statistics', {})
    return {'n_boot': context.get('bootstrap', {}).get('n_boot', 2000),
            'n_permutations': context.get('bootstrap', {}).get('n_permutations', 99999),
            'beta_robustness': context.get('beta_robustness', [.25, 1.]),
            'pairs': stats.get('confirmatory_pairs', [list(p) for p in CONFIRMATORY_PAIRS]),
            'controls': declared.get('comparison_controls', {}),
            'alpha': stats.get('alpha', .05), 'correction': stats.get('correction', 'holm')}
