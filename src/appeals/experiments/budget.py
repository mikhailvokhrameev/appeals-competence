"""Execution schedule and conservative bounds for declared research methods."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar

from appeals.models import registry

METRICS = ('lr_fits', 'policy_optimizations', 'logical_llm_calls', 'tokens', 'network_attempts')


_context = ContextVar("research_request_context", default=None)


@contextmanager
def request_context(*, max_input_tokens, context_window, count_tokens):
    """Bind a verified prompt counter to this execution, including cache hits."""
    token = _context.set((max_input_tokens, context_window, count_tokens))
    try:
        yield
    finally:
        _context.reset(token)


def check_request_context(messages, max_output):
    bound = _context.get()
    if bound is None:
        return
    max_input, window, counter = bound
    if (not callable(counter) or type(max_input) is not int or type(window) is not int
            or type(max_output) is not int or not 1 <= max_output <= 64):
        raise ValueError("missing verified context budget")
    size = counter(messages)
    if type(size) is not int or size < 0 or size > max_input or size + max_output > window:
        raise ValueError("request exceeds context budget")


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
            raise ValueError(f'budget exceeded: {metric}')
