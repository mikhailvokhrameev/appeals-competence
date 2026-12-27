"""Рисунки PNG 300 dpi из comparison.json."""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from appeals.report import REPO_ROOT, load_report


def build_figures(experiment: str, *, results_root=REPO_ROOT / 'experiments/results',
                  out=REPO_ROOT / 'build/generated', report_config=None) -> list[Path]:
    data, config, synthetic = load_report(experiment, results_root, report_config)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    marks = ' — СИНТЕТИКА, ПРОВЕРКА КОНТУРА' if synthetic else ''
    paths = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout='constrained')
    for ax, cost_key, label in zip(axes, ['seconds', 'network_attempts'], ['Время, с / 1000 обращений', 'Сетевые попытки / 1000 обращений']):
        for name, entry in data['methods'].items():
            est, lo, hi = entry['metrics']['fbeta']
            if est is None:
                continue
            cost = entry['cost_per_1000']
            if cost_key not in cost:
                continue
            x = cost[cost_key]
            point, = ax.plot(x, est, 'o', label=name)
            if lo is not None and hi is not None:
                midpoint = (lo + hi) / 2
                ax.errorbar(x, midpoint, yerr=[[midpoint - lo], [hi - midpoint]],
                            fmt='none', capsize=3, color=point.get_color())
        ax.set(xlabel=label, ylabel=f"Fβ (β = {data['beta']}); 95 % ДИ", ylim=(-.02, 1.03))
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7, loc='best')
    number = config['figures']['quality_cost']
    fig.suptitle(f'Рисунок {number} — Качество и стоимость{marks}', fontsize=10)
    path = out / f"fig-{number.replace('.', '-')}-quality-cost.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    paths.append(path)
    fig, ax = plt.subplots(figsize=(7, 4.6), layout='constrained')
    for name, entry in data['methods'].items():
        curve = sorted(entry['precision_keep_curve'], key=lambda p: p['keep_share'])
        ax.plot([p['keep_share'] for p in curve], [p['precision'] for p in curve], '.-', markersize=3, label=f"{name} (рабочих точек: {entry['metrics'].get('attainable_working_points', 'н/д')})")
    ax.set(xlabel='Доля оставляемого потока', ylabel='Точность класса «ЦБ»', xlim=(0, 1.02), ylim=(0, 1.03))
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)
    number = config['figures']['precision_keep']
    ax.set_title(f'Рисунок {number} — Точность и доля потока{marks}', fontsize=10)
    path = out / f"fig-{number.replace('.', '-')}-precision-keep.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    paths.append(path)
    return paths
