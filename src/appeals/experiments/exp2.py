"""Paired outer evaluation on a dev-only frame; no holdout loader or split accepted."""
from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Integral
import numpy as np
import pandas as pd
from appeals.eval.metrics import binary_metrics


def fractional_train_sizes(n_train: int) -> tuple[int | str, ...]:
    """Return the three ceiling targets and the full training subset."""
    return tuple((n_train * numerator + 3) // 4 for numerator in (1, 2, 3)) + ('all',)


@dataclass(frozen=True)
class _PreparedCurve:
    parts: tuple = field(repr=False)
    protocol: object = field(repr=False)
    configuration: tuple | None = field(repr=False)


def prepare_learning_curve(dev, *, outer_folds, train_sizes, selection_protocol,
                           stage='dev', seed=42, k_values=()):
    """Materialize every prefix and validate every inner fit before evaluation."""
    from appeals.eval.selection import validate_candidates
    from appeals.experiments.nested_cv import _check_fit
    from appeals.experiments.preflight import _validate_labels, build_inner_folds

    if stage != 'dev' or dev.attrs.get('stage', 'dev') != 'dev':
        raise ValueError('learning curve requires dev only')
    if not {'group', 'label'} <= set(dev) or dev.empty:
        raise ValueError('nonempty labeled grouped dev required')

    grouped = isinstance(selection_protocol, GroupedSelectionProtocol)
    configuration = None
    specs = ()
    if grouped:
        if not {'id', 'banks', 'category', 'text'} <= set(dev):
            raise ValueError('id, banks, category and text columns are required')
        if dev.id.isna().any() or dev.id.astype(str).duplicated().any():
            raise ValueError('learning curve requires unique IDs after string conversion')
        configuration = deepcopy(selection_protocol._configuration())
        specs = validate_candidates(selection_protocol.candidates)
    if not callable(train_sizes):
        train_sizes = tuple(train_sizes)
    prepared = []
    failures = []
    for number, outer in enumerate(outer_folds):
        if isinstance(outer, dict):
            repeat, fold = outer['repeat'], outer['fold']
            train_idx, val_idx = outer['train_idx'], outer['val_idx']
        else:
            repeat, fold = 0, number
            train_idx, val_idx = outer
        ti, vi = list(train_idx), list(val_idx)
        if any(
            not isinstance(i, Integral) or isinstance(i, (bool, np.bool_))
            or i < 0 or i >= len(dev) for i in ti + vi
        ) or not ti or not vi or len(set(ti + vi)) != len(ti) + len(vi):
            raise ValueError('invalid outer fold')
        train, val = dev.iloc[ti], dev.iloc[vi]
        if set(train.group) & set(val.group):
            raise ValueError('outer group leakage')
        for subset in (train, val):
            if any((dev.group == g).sum() != (subset.group == g).sum() for g in subset.group.unique()):
                raise ValueError('partial outer group')
        if grouped or k_values:
            _validate_labels(val.label, (), context=f'repeat={repeat} fold={fold} outer validation')

        sizes = train_sizes(len(train)) if callable(train_sizes) else train_sizes
        groups = train.group.unique().copy()
        np.random.default_rng(seed + number).shuffle(groups)
        cumulative = train.group.value_counts().reindex(groups).cumsum().to_numpy()
        for size in sizes:
            if size != 'all' and (type(size) is not int or size <= 0):
                raise ValueError('invalid training size')
            base = dict(repeat=repeat, fold=fold, size=size, target_size=size,
                        actual_size=0, validation_size=len(val), status='unavailable')
            if size != 'all' and size > len(train):
                prepared.append((base, None, val, None))
                continue
            count = len(groups) if size == 'all' else np.searchsorted(cumulative, size) + 1
            subset = train[train.group.isin(groups[:count])].copy()
            base['actual_size'] = len(subset)
            folds = None
            if grouped or k_values:
                try:
                    folds = build_inner_folds(
                        subset,
                        inner_folds=selection_protocol.inner_folds if grouped else 5,
                        seed=selection_protocol.seed if grouped else seed,
                        k_values=k_values,
                    )
                    for spec in specs:
                        _check_fit(subset, spec)
                        for tr, _ in folds:
                            _check_fit(subset.iloc[tr], spec)
                except ValueError as exc:
                    failures.append(
                        f'repeat={repeat} fold={fold} target_size={size} '
                        f'actual_size={len(subset)}: {exc}'
                    )
            prepared.append((base, subset, val, folds))
    if failures:
        raise ValueError('ineligible learning curve sizes:\n' + '\n'.join(failures))
    return _PreparedCurve(tuple(prepared), selection_protocol, configuration)


def _check_prepared(prepared, selection_protocol):
    grouped = isinstance(selection_protocol, GroupedSelectionProtocol)
    configuration = selection_protocol._configuration() if grouped else None
    if selection_protocol is not prepared.protocol or configuration != prepared.configuration:
        raise ValueError('learning curve requires the prepared protocol without configuration changes')


def evaluate_learning_curves(prepared_curves, *, protocol, probe_context=None, beta=.5, plan=False,
                             progress=None):
    """Admit every method and prefix together before fitting the first model."""
    from collections import Counter
    from appeals.experiments.budget import (
        METRICS, build_execution_graph, stage_graph, stage_request_context, summarize_budget, validate_budget,
    )
    from appeals.experiments.execution import BudgetError, index_graph
    prepared_curves = list(prepared_curves)
    if not prepared_curves:
        raise BudgetError("curve: at least one prepared method required")
    estimates = Counter(dict.fromkeys(METRICS, 0))
    work = []
    settings = prepared_curves[0].protocol.settings
    paired = None
    paired_counts = None
    for prepared in prepared_curves:
        selection = prepared.protocol
        _check_prepared(prepared, selection)
        if not isinstance(selection, GroupedSelectionProtocol) or selection.settings != settings:
            raise BudgetError("curve: shared execution settings required")
        membership = {}
        counts = Counter()
        for base, subset, val, _ in prepared.parts:
            key = (base["repeat"], base["fold"], base["size"])
            ids = (None if subset is None else tuple(subset.id.astype(str)), tuple(val.id.astype(str)))
            if key in membership and membership[key] != ids:
                raise BudgetError("curve: ambiguous paired prefix")
            membership[key] = ids
            counts[key] += 1
        if paired is not None and paired != membership:
            raise BudgetError("curve: paired validation and training prefix IDs must match for every key")
        if paired_counts is not None and paired_counts != counts:
            raise BudgetError("curve: paired point multiplicity must match for every key")
        paired, paired_counts = membership, counts

    for prepared in prepared_curves:
        selection = prepared.protocol
        folds = [dict(inner_folds=inner, train_idx=range(len(subset)), val_idx=range(len(val)))
                 for _, subset, val, inner in prepared.parts if subset is not None]
        name = selection.candidates[0]["method"]
        if plan:
            nodes = build_execution_graph({"grids": {name: selection.candidates}}, folds, stage="curve")
            estimates.update(summarize_budget(nodes))
            continue
        nodes = stage_graph(protocol, folds, stage="curve", settings=settings,
                            grids={name: selection.candidates}, synthetic_auto_scoring=settings.fake_backends, probe_context=probe_context) if folds else []
        estimates.update(summarize_budget(nodes))
        work.append((prepared, index_graph(nodes), [n for n in nodes if n['operation'] == 'outer_selection']))
    if plan:
        return dict(estimates)
    limits = protocol.get('synthetic_budget' if settings.fake_backends else 'stage_limits', {}).get('curve')
    try:
        validate_budget(estimates, limits)
    except ValueError as exc:
        raise BudgetError(f"curve: {exc}") from exc
    with stage_request_context(protocol, settings, "curve", calls=estimates["logical_llm_calls"], probe_context=probe_context):
        results = []
        for number, (prepared, index, jobs) in enumerate(work, start=1):
            if progress is not None:
                progress(f'Расчёт метода {number} из {len(work)}')
            results.append(_evaluate_prepared(prepared, selection_protocol=prepared.protocol,
                                              beta=beta, index=index, jobs=jobs))
        return results


def evaluate_learning_curve(prepared, *, selection_protocol, beta=.5, protocol=None):
    _check_prepared(prepared, selection_protocol)
    if isinstance(selection_protocol, GroupedSelectionProtocol):
        if protocol is None:
            from appeals.models.keywords import REPO_ROOT
            import yaml
            protocol = yaml.safe_load((REPO_ROOT / 'experiments/configs/protocol.yaml').read_text())
        return evaluate_learning_curves([prepared], protocol=protocol, beta=beta)[0]
    return _evaluate_prepared(prepared, selection_protocol=selection_protocol, beta=beta)


def _evaluate_prepared(prepared, *, selection_protocol, beta, index=None, jobs=()):
    from appeals.experiments.execution import execute_job
    grouped = isinstance(selection_protocol, GroupedSelectionProtocol)
    jobs = iter(jobs)
    rows = []
    for base, subset, val, folds in prepared.parts:
        if subset is None:
            rows.append(base.copy())
            continue
        with execute_job(index, next(jobs) if grouped else None):
            if grouped:
                frozen = selection_protocol(subset.copy(), folds=folds)
            else:
                frozen = selection_protocol(subset.copy())
            predictions = np.asarray(frozen.predict(val.copy()))
        if predictions.shape != (len(val),) or not np.isin(predictions, [0, 1]).all():
            raise ValueError('frozen procedure must return binary predictions')
        rows.append({**base, 'status': 'evaluated',
                     **({'selected_spec': frozen.selected_spec, 'threshold': frozen.threshold}
                        if grouped else {}),
                     **binary_metrics(val.label.to_numpy(), predictions, beta)})
    return pd.DataFrame(rows)


def learning_curve(dev, *, outer_folds, train_sizes, selection_protocol,
                   stage='dev', seed=42, beta=.5, k_values=(), protocol=None):
    """Evaluate inner selection on whole-group prefixes of paired outer folds.

    Supply integer sizes or a callable returning sizes for each outer train length.
    Results are descriptive fold estimates.
    """
    prepared = prepare_learning_curve(
        dev, outer_folds=outer_folds, train_sizes=train_sizes,
        selection_protocol=selection_protocol, stage=stage, seed=seed, k_values=k_values,
    )
    return evaluate_learning_curve(prepared, selection_protocol=selection_protocol, beta=beta, protocol=protocol)


class GroupedSelectionProtocol:
    """Executable inner grouped OOF adapter using the experiment-1 model contract.

    The finite candidate list and fold count are declared before outer evaluation.
    Models, including few-shot examples and learned routing, see only inner train;
    after exact selection the chosen specification is refitted on outer train.
    No holdout reservation, artifact freeze or loader is involved.
    """
    def __init__(self, candidates, settings, *, inner_folds=5, seed=42, beta=.5):
        if not candidates or type(inner_folds) is not int or inner_folds<2:
            raise ValueError('finite candidates and at least two inner folds required')
        self.candidates=deepcopy(candidates)
        self.settings=settings
        self.inner_folds=inner_folds
        self.seed=seed
        self.beta=beta

    def _configuration(self):
        return self.candidates, self.settings, self.inner_folds, self.seed, self.beta

    def __call__(self, train, *, folds=None):
        import json
        from appeals.eval.selection import validate_candidates
        candidates = validate_candidates(self.candidates)
        from appeals.experiments.preflight import build_inner_folds
        from appeals.data.split import Split
        from appeals.eval.harness import run_dev, _part, _indexed, _predict, _validate_decisions, _require_finite
        from appeals.models import registry
        if set(train.label)!={0,1} or train.group.nunique()<self.inner_folds:
            raise ValueError('insufficient classes/groups for declared inner CV')
        train=train.copy()
        train['id']=train.id.astype(str)
        ids=train.id.to_numpy()
        if folds is None:
            folds = build_inner_folds(train, inner_folds=self.inner_folds, seed=self.seed)
        id_folds = [(ids[tr].tolist(), ids[va].tolist()) for tr, va in folds]
        split=Split([],ids.tolist(),[id_folds],self.seed,groups=dict(zip(ids,train.group)))
        from appeals.experiments.execution import at, candidate_path, planned, train_model
        results = []
        for spec in candidates:
            with at(candidate_path(spec, winner=False)):
                results.append(run_dev(spec, train, split, self.settings, self.beta, freeze_final=False))
        winner = planned("select", "select", len(train), min, results,
                         key=lambda r: (-r.dev_metrics['fbeta'], r.cost.llm_calls,
                                        r.cost.tokens_in+r.cost.tokens_out,
                                        json.dumps(r.selected_spec, sort_keys=True, ensure_ascii=False, default=str)))
        branch = candidate_path(winner.selected_spec, winner=True)
        model = train_model(branch + '/refit', winner.selected_spec, self.settings, _part(_indexed(train, split),split.dev_ids))
        threshold=winner.threshold
        class FrozenPredictor:
            selected_spec = winner.selected_spec
            threshold = winner.threshold
            def predict(self, val):
                val=val.copy();val['id']=val.id.astype(str)
                texts=val.text.astype(str).tolist()
                meta=val[['id','banks','category','group']].reset_index(drop=True)
                scores=planned(branch + '/val', 'predict', len(texts), _predict, model, texts, meta)
                _require_finite(scores, 'outer validation')
                _validate_decisions(scores, winner.score_kind)
                return scores.astype(int) if threshold is None else scores>=threshold
        return FrozenPredictor()
