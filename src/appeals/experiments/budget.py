"""Execution schedule and conservative bounds for declared research methods."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable

from appeals.models import registry
from appeals.experiments.execution import BudgetError, index_graph

METRICS = ('lr_fits', 'policy_optimizations', 'logical_llm_calls', 'tokens', 'network_attempts')


_live_admission = ContextVar("research_live_admission", default=False)
_RequestContext = tuple[int | None, int | None, Callable[[list[dict]], int] | None, str, list[int | None]]
_context: ContextVar[_RequestContext | None] = ContextVar("research_request_context", default=None)
_verified_context = ContextVar("verified_research_tokenizer", default=None)
_nested_byte_ceiling: ContextVar[int | None] = ContextVar("nested_byte_ceiling", default=None)


@dataclass(frozen=True)
class VerifiedProbeContext:
    """Author-verified deployment window and token counter, including chat framing."""

    context_window: int
    count_tokens: Callable[[list[dict]], int]
    tokenizer_fingerprint: str

    def __post_init__(self):
        if (type(self.context_window) is not int or self.context_window <= 64
                or not callable(self.count_tokens) or not self.tokenizer_fingerprint):
            raise BudgetError("probes: invalid verified context parameters")


@contextmanager
def request_context(*, max_input_tokens, context_window, count_tokens, stage="research", calls=None):
    """Bind a verified prompt counter to this execution, including cache hits."""
    token = _context.set((max_input_tokens, context_window, count_tokens, stage, [calls, calls]))
    try:
        yield
    finally:
        _context.reset(token)


@contextmanager
def nested_byte_envelope(max_input_bytes: int):
    """Enforce the byte envelope of an admitted nested run without estimating tokens."""
    if type(max_input_bytes) is not int or max_input_bytes <= 0 or _context.get() is not None:
        raise BudgetError("invalid nested input envelope")
    token = _nested_byte_ceiling.set(max_input_bytes)
    try:
        yield
    finally:
        _nested_byte_ceiling.reset(token)


def validate_request_size(messages, max_output, *, required=False):
    bound = _context.get()
    if bound is None:
        ceiling = _nested_byte_ceiling.get()
        if ceiling is not None:
            size = sum(len(message["content"].encode("utf-8")) for message in messages)
            if size > ceiling or type(max_output) is not int or not 1 <= max_output <= 64:
                raise BudgetError("request exceeds the admitted nested byte envelope")
            return
        if required:
            raise BudgetError("verified context budget required for example selection")
        return
    max_input, window, counter, stage, _ = bound
    if (not callable(counter) or type(max_input) is not int or type(window) is not int
            or type(max_output) is not int or not 1 <= max_output <= 64):
        raise BudgetError(f"{stage}: missing verified context budget")
    size = counter(messages)
    if type(size) is not int or size < 0 or size > max_input or size + max_output > window:
        raise BudgetError(f"{stage}: request exceeds context budget: input {size} (limit {max_input}), "
                          f"input + output {size} + {max_output} (limit {window})")


def check_request_context(messages, max_output):
    from appeals.experiments.execution import charge_logical_request
    charge_logical_request()
    validate_request_size(messages, max_output)
    bound = _context.get()
    if bound is None:
        return
    _, _, _, stage, remaining = bound
    if remaining[0] is not None:
        if remaining[0] <= 0:
            limit = remaining[1]
            assert limit is not None
            raise BudgetError(f"{stage}: logical requests {limit + 1} exceed limit {limit}")
        remaining[0] -= 1


def require_probe_admission(*, live):
    from appeals.experiments.execution import active_operation
    node = active_operation()
    if live and (not _live_admission.get() or node is None or node["operation"] != "technical_probe"):
        raise BudgetError("probes: live transport requires an admitted probe graph")
    guard = _context.get()
    if (live or guard is not None) and (guard is None or guard[3] != "probes" or guard[4][0] is None):
        raise BudgetError("probes: explicit request budget and verified context required")


@contextmanager
def stage_request_context(protocol, settings, stage, calls=None, *, probe_context=None):
    probe_context = probe_context or _verified_context.get()
    maximum = protocol.get("search", {}).get("budget", {}).get("max_input_tokens_per_call")
    window = maximum + 64 if type(maximum) is int else None
    count_tokens = None
    if settings.fake_backends:
        count_tokens = lambda messages: sum(len(m["content"].split()) for m in messages)
    elif isinstance(probe_context, VerifiedProbeContext):
        window, count_tokens = probe_context.context_window, probe_context.count_tokens
    verified = _verified_context.set(probe_context)
    admitted = _live_admission.set(not settings.fake_backends and protocol.get("execution_admitted") is True)
    try:
        with request_context(max_input_tokens=maximum, context_window=window, count_tokens=count_tokens,
                             stage=stage, calls=calls):
            yield
    finally:
        _live_admission.reset(admitted)
        _verified_context.reset(verified)


def check_transport_identity(*, live):
    guard = _context.get()
    if guard is not None and live and not _live_admission.get():
        raise BudgetError(f"{guard[3]}: real transport requires explicit real-stage admission")


def check_transport_attempt(*, live, attempt):
    """Charge every attempted transport call, including 503 retries."""
    from appeals.experiments.execution import charge_network_attempt
    check_transport_identity(live=live)
    charge_network_attempt(attempt)


def stage_graph(protocol, folds, *, stage, settings, probe_context=None, plan=False, **inputs):
    probe_context = probe_context or _verified_context.get()
    limits = protocol.get("synthetic_budget" if settings.fake_backends else "stage_limits", {}).get(stage)
    maximum = protocol.get("search", {}).get("budget", {}).get("max_input_tokens_per_call")
    try:
        nodes = build_execution_graph({**inputs, "max_input_tokens_per_call": maximum}, folds, stage=stage)
        index = index_graph(nodes)
        if stage in {"curve", "nested", "dev"}:
            for method, grid in inputs["grids"].items():
                for j in range(len(folds)):
                    root = f"{stage}/{method}/{j}"
                    required = [root]
                    if method == "cascade" and stage != "curve":
                        required.extend([root + "/first_stage_spec", root + "/second_stage_spec"])
                    if any(key not in index for key in required):
                        raise BudgetError("incomplete outer selection schedule")
                if stage == "dev" and f"dev/{method}/freeze" not in index:
                    raise BudgetError("missing final selection and freeze")
        if any(n["logical_calls_bound"] and n["tokens_bound"] != n["logical_calls_bound"] * (maximum + 64)
               for n in nodes):
            raise BudgetError("inconsistent token budget")
        if plan:
            return nodes
        estimate = summarize_budget(nodes)
        validate_budget(estimate, limits)
        if not settings.fake_backends:
            if protocol.get("execution_admitted") is not True:
                raise BudgetError("author admission required")
            if estimate["logical_llm_calls"] and (
                not isinstance(probe_context, VerifiedProbeContext)
            ):
                raise BudgetError("verified token counter required before real LLM calls")
    except ValueError as exc:
        raise BudgetError(f"{stage}: {exc}") from exc
    return nodes


def stage_runner(nodes, *, protocol, settings, stage, root, probe_context=None):
    """Retain per-stage request and operation balances across interleaved rows."""
    from contextvars import copy_context
    from appeals.experiments.execution import execute_job
    with execute_job(index_graph(nodes), {"key": root}), stage_request_context(
            protocol, settings, stage, calls=summarize_budget(nodes)["logical_llm_calls"],
            probe_context=probe_context):
        context = copy_context()
    return context.run


def run_technical_probes(protocol, *, settings, probes, request, probe_context=None):
    """Issue the declared synthetic probe requests under a separate stage."""
    from appeals.experiments.execution import planned
    nodes = stage_graph(protocol, [], stage="probes", settings=settings, probes=probes,
                        probe_context=probe_context)
    run = stage_runner(nodes, protocol=protocol, settings=settings, stage="probes", root="probe",
                       probe_context=probe_context)
    def repeat(spec):
        return [request(spec) for _ in range(spec["requests"])]
    return [run(planned, str(i), "technical_probe", node["n_records"], repeat, node["resolved_spec"])
            for i, node in enumerate(nodes)]


def _children(spec):
    if spec['method'] == 'hybrid':
        return spec['cheap'], spec['llm']
    if spec['method'] == 'cascade':
        if 'first_stage_spec' not in spec:
            raise ValueError('budget requires learned cascade component specifications')
        return spec['first_stage_spec'], spec['second_stage_spec']
    return ()


def build_execution_graph(protocol: dict, folds: list[dict], *, stage: str) -> list[dict]:
    """Expand the same grouped-selection jobs dispatched by the nested executor.

    A winner is unknown until inference. Alternative branches share a choice
    key. The summary takes a coordinatewise maximum over whole branches.
    Groups in routing validation partition their parent once, so their total
    prediction size is exact. Child training sizes use the whole parent bound.
    """
    if stage not in {'nested', 'curve', 'dev', 'holdout', 'exp3', 'probes'}:
        raise ValueError(f'missing execution schedule for {stage}')
    nodes = []
    input_limit = protocol.get('max_input_tokens_per_call')
    if stage != 'probes' and not protocol.get('grids'):
        raise ValueError('nonempty candidate grids required')

    def add(key, operation, n, spec, *, deps=(), calls=0, choice=None, **extra):
        if type(n) is not int or n < 0:
            raise ValueError('invalid record bound')
        if calls and (type(input_limit) is not int or input_limit < 1):
            raise ValueError('missing max_input_tokens_per_call')
        nodes.append(dict(key=key, operation=operation, n_records=n, resolved_spec=spec,
                          dependencies=list(deps), logical_calls_bound=calls,
                          tokens_bound=calls * ((input_limit or 0) + 64), choice=choice, **extra))
        return key

    def predict(key, spec, n, deps, choice):
        children = _children(spec)
        if children:
            for i, child in enumerate(children):
                deps = [predict(f'{key}/{i}', child, n, deps, choice)]
        calls = 0
        if spec['method'] in {'llm_zero', 'llm_verify', 'llm_few'}:
            mode = spec.get('scoring', spec.get('scoring_mode'))
            if mode is None and protocol.get('synthetic_auto_scoring'):
                mode = 'votes'  # FakeLLM auto mode takes at most n_runs calls.
            if mode not in {'votes', 'label_logprobs'} or spec['max_tokens'] > 64:
                raise ValueError('budget requires explicit scoring and at most 64 output tokens')
            runs = spec['n_runs'] if mode == 'votes' else 1
            if type(runs) is not int or runs < 1:
                raise ValueError('invalid vote count')
            calls = n * runs
        return add(key, 'predict', n, spec, deps=deps, calls=calls, choice=choice)

    def construct(key, spec, deps, choice):
        components = [construct(f'{key}/{i}', child, deps, choice)
                      for i, child in enumerate(_children(spec))]
        return add(key, 'build', 0, spec, deps=[*deps, *components], choice=choice)

    def fit(key, spec, n, deps, choice, built=None):
        if built is None:
            built = construct(key + '/build', spec, deps, choice)
        deps = [*deps, built]
        children = _children(spec)
        if children:
            k = spec.get('n_splits', 3)
            oof = []
            for i, child in enumerate(children):
                fits = [fit(f'{key}/{i}/fold-{j}', child, n, deps, choice) for j in range(k)]
                oof.append(predict(f'{key}/{i}/oof', child, n, fits, choice))
            policy = add(f'{key}/route', 'policy_optimization', n, spec, deps=oof, choice=choice)
            deps = [fit(f'{key}/{i}/refit', child, n, [policy], choice, built=f'{built}/{i}')
                    for i, child in enumerate(children)]
        op = 'lr_fit' if spec['method'] in {'encoder_lr', 'tfidf_lr'} else 'fit'
        return add(key, op, n, spec, deps=deps, choice=choice)

    def selection(key, grid, inner, train_size, val_size, job, fold_index, component=None, deps=()):
        scores = []
        for i, spec in enumerate(grid):
            for j, (train, val) in enumerate(inner):
                root = f'{key}/candidate-{i}/fold-{j}'
                trained = fit(root + '/fit', spec, len(train), deps, None)
                scores.append(predict(root + '/val', spec, len(val), [trained], None))
        selected = add(key + '/select', 'select', train_size, grid, deps=scores)
        ends = []
        for i, spec in enumerate(grid):
            choice = (key, i)
            root = f'{key}/winner-{i}'
            end = fit(root + '/refit', spec, train_size, [selected], choice)
            if val_size:
                end = predict(root + '/val', spec, val_size, [end], choice)
            ends.append(end)
        add(key, job, val_size or train_size, grid, deps=ends,
            method=name, fold_index=fold_index, component=component)

    if stage == 'probes':
        probes = protocol.get('probes')
        if not probes:
            raise ValueError('missing technical probe request schedule')
        for j, request in enumerate(probes):
            calls = request.get('requests')
            if type(calls) is not int or calls < 1:
                raise ValueError('missing technical probe request count')
            add(f'probe/{j}', 'technical_probe', calls, request, calls=calls)
        return nodes

    for name, candidates in protocol['grids'].items():
        grid = [registry.resolve_spec(s) for s in candidates]
        if not grid or any(s['method'] != name for s in grid):
            raise ValueError('inconsistent candidate grid')
        if stage == 'exp3':
            if len(grid) != 1 or not protocol.get('scenarios', {}).get(name):
                raise ValueError('exp3 requires selected spec and declared scenarios')
            for j, _ in enumerate(protocol['scenarios'][name]):
                add(f'exp3/{name}/{j}', 'policy_optimization', protocol['n_dev'], grid[0])
            if 'n_holdout' in protocol and _children(grid[0]):
                # Additional calls are the subset of stage-two requests that the
                # binary policy skipped. Bound the union independently for exp3.
                predict(f'exp3/{name}/additional-second', _children(grid[0])[1],
                        protocol['n_holdout'], [], None)
            continue
        if stage == 'holdout':
            if len(grid) != 1:
                raise ValueError('holdout requires frozen selected spec')
            predict(f'holdout/{name}', grid[0], protocol['n_holdout'], [], None)
            continue
        if not folds:
            raise ValueError('missing selection folds')
        for j, f in enumerate(folds):
            root = f'{stage}/{name}/{j}'
            args = (f['inner_folds'], len(f['train_idx']), len(f['val_idx']))
            selection(root, grid, *args, 'outer_selection', j)
            if name == 'cascade' and stage != 'curve':
                for component in ('first_stage_spec', 'second_stage_spec'):
                    if any(spec[component] != grid[0][component] for spec in grid):
                        raise ValueError('control selection requires unique component')
                    selection(f'{root}/{component}', [grid[0][component]], *args,
                              'outer_control', j, component, deps=[root])
        if stage == 'dev':
            final = [pair for repeat in protocol['final_folds'] for pair in repeat]
            if not final:
                raise ValueError('missing final OOF schedule')
            selection(f'dev/{name}/freeze', grid, final, protocol['n_dev'], 0,
                      'final_selection', None)
    return nodes


def summarize_budget(nodes: list[dict]) -> dict:
    totals = Counter(dict.fromkeys(METRICS, 0))
    alternatives = defaultdict(lambda: defaultdict(Counter))
    for n in nodes:
        calls = n['logical_calls_bound']
        current = dict(lr_fits=int(n['operation'] == 'lr_fit'),
                       policy_optimizations=int(n['operation'] == 'policy_optimization'),
                       logical_llm_calls=calls, tokens=n['tokens_bound'], network_attempts=5*calls)
        if n['choice'] is None:
            totals.update(current)
        else:
            group, branch = n['choice']
            alternatives[group][branch].update(current)
    for branches in alternatives.values():
        totals.update({m: max(branch[m] for branch in branches.values()) for m in METRICS})
    return dict(totals)


def validate_budget(estimate: dict, limits: dict) -> None:
    for metric in METRICS:
        limit = (limits or {}).get('max_' + metric)
        if type(limit) is not int or limit < 0:
            raise ValueError(f'missing or invalid budget limit: max_{metric}')
        if type(estimate.get(metric)) is not int or not 0 <= estimate[metric] <= limit:
            raise BudgetError(f'budget exceeded: {metric} {estimate.get(metric)} (limit {limit})')
