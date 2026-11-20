"""Dispatch model operations from the admitted graph in research entry points."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar

from appeals.config import ConfigError


class BudgetError(ConfigError, ValueError):
    """A planned stage cannot execute within its declared limits."""


_active = ContextVar('research_execution', default=None)
_location = ContextVar('research_operation', default='')


def index_graph(nodes):
    """Check the complete graph before the first operation can run."""
    index = {}
    for node in nodes:
        key = node['key']
        if key in index or any(dep not in index for dep in node['dependencies']):
            raise BudgetError(f'invalid budget graph dependency for {key}')
        index[key] = node
    return index


@contextmanager
def execute_job(index, job):
    if index is None:
        yield
        return
    token = _active.set((index, Counter()))
    root = _location.set(job['key'])
    try:
        yield
    finally:
        _location.reset(root)
        _active.reset(token)


@contextmanager
def at(suffix):
    token = _location.set(f'{_location.get()}/{suffix}')
    try:
        yield
    finally:
        _location.reset(token)


def candidate_path(spec, *, winner):
    active = _active.get()
    if active is None:
        return 'legacy'
    grid = active[0][_location.get()]['resolved_spec']
    return f'{"winner" if winner else "candidate"}-{grid.index(spec)}'


def planned(suffix, operation, n, action, *args, **kwargs):
    """Execute a required graph node. Predictions may be consumed in batches."""
    active = _active.get()
    if active is None:
        return action(*args, **kwargs)
    with at(suffix):
        key = _location.get()
        index, used = active
        node = index.get(key)
        if node is None or node['operation'] != operation:
            raise BudgetError(f'unplanned {operation}: {key}')
        amount = n if operation == 'predict' else 1
        capacity = node['n_records'] if operation == 'predict' else 1
        if used[key] + amount > capacity or n > node['n_records']:
            raise BudgetError(f'operation exceeds {key} record or invocation limit')
        used[key] += amount
        return action(*args, **kwargs)


def active_operation():
    active = _active.get()
    if active is None:
        return None
    return active[0].get(_location.get())


def charge_logical_request():
    active = _active.get()
    if active is None:
        return
    node = active_operation()
    if node is None or node["operation"] not in {"predict", "technical_probe"}:
        raise BudgetError("logical request outside a planned inference operation")
    balance = (node["key"], "logical_calls")
    if active[1][balance] >= node["logical_calls_bound"]:
        raise BudgetError(f'{node["key"]}: logical request limit exhausted')
    active[1][balance] += 1


def fit_operation(spec):
    return 'lr_fit' if spec['method'] in {'encoder_lr', 'tfidf_lr'} else 'fit'


def train_model(suffix, spec, settings, parts):
    from appeals.models import registry
    model = planned(suffix + '/build', 'build', 0, registry.build, spec, settings)
    planned(suffix, fit_operation(spec), len(parts[0]), model.fit, *parts)
    return model
