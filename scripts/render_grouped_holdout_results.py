import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
parser = argparse.ArgumentParser(description='Построить таблицы и рисунок из агрегата эксперимента')
parser.add_argument('--input', type=Path, default=Path('experiments/results/exp1-grouped-holdout.json'), help='Путь к входному агрегату JSON')
args = parser.parse_args()
if not args.input.is_file():
    parser.error(f'Входной агрегат не найден: {args.input}')
a=json.loads(args.input.read_text())
Path("build/generated").mkdir(parents=True, exist_ok=True)
names=dict(all_cb='Все — ЦБ',tfidf_lr='TF-IDF + LR',encoder_lr='Энкодер + LR',llm_zero='LLM zero-shot',llm_few='LLM few-shot',llm_verify='LLM-проверка',cascade='Каскад',hybrid='Гибрид',cascade_first_stage='Первый этап каскада',cascade_verify_all='Проверка всех обращений')
def f(v): return '—' if v is None else f'{v:.3f}'.replace('.',',')
def table(head,rows):return '\n'.join('| '+' | '.join(row)+' |' for row in [head,['---']*len(head),*rows])
rows=[]
for k,v in a['methods'].items():
    m = v['metrics']
    f1_cb = m.get('class_1', {}).get('f1', m.get('f1'))
    rows.append([names[k], f(m['fbeta'][0]), '–'.join(map(f, m['fbeta'][1:])),
                 f(m['precision'][0]), f(m['recall'][0]), f(f1_cb), f(m.get('macro_f1'))])
parts = [
    'Таблица 1.1 — Качество бинарной классификации на отложенной выборке',
    table(['Метод', 'F₀․₅', '95%-й интервал F₀․₅', 'Точность ЦБ', 'Полнота ЦБ',
           'F₁ ЦБ', 'Macro-F₁'], rows),
    'F₁ класса «ЦБ» и macro-F₁ приведены как точечные оценки. Прочерк означает отсутствие оценки.',
]
rows=[]
for k,v in a['confirmatory_pairs'].items():
 x,y=k.split(' vs '); d=v['fbeta_difference_ci']
 rows.append([f'{names[x]} / {names[y]}',f(d[0]),f'[{f(d[1])}; {f(d[2])}]',f(v['holm']['adjusted_pvalue'])])
parts+=['Таблица 1.2 — Парные разности F₀․₅ и скорректированные p-значения',table(['Пара','Разность','95%-й интервал','p Холма'],rows)]
rows=[]
for k,vs in a['three_outcomes'].items():
 for v in vs:
  rows.append([names[k],f(v['x'])+'/'+f(v['y_max']),str(v['counts']['keep']),str(v['counts']['cut']),str(v['counts']['review']),f(v['precision_keep']),f(v['cb_share_cut'])])
parts+=['Таблица 1.3 — Исследовательские сценарии трёх исходов',table(['Метод','X/Y','Оставить','Отсечь','Проверить','Точн.','Доля ЦБ'],rows)]
parts+=['В таблице 1.3 приведены числа обращений по ветвям. Прочерк означает, что соответствующая ветвь пуста.']
Path('build/generated/exp1-exp3-tables.md').write_text('\n\n'.join(parts)+'\n')

subgroup_rows = []
for subgroup, title in [('banks', 'Банки и кредиты'), ('other', 'Остальные')]:
    for method, result in a['methods'].items():
        metrics = result.get('subgroups', {}).get(subgroup) or {}
        n = metrics.get('n')
        n_pos = metrics.get('n_pos')
        n_neg = n - n_pos if n is not None and n_pos is not None else None
        sizes = [str(value) if value is not None else '—'
                 for value in (n, metrics.get('n_groups'), n_pos, n_neg)]
        point, *bounds = metrics.get('fbeta') or [None]
        interval = '—'
        if len(bounds) == 2 and None not in bounds:
            low, high = bounds
            interval = f'[{f(low)}; {f(high)}]'
        subgroup_rows.append([title, names[method], *sizes, f(point), interval])
subgroup_table = [
    'Таблица 1.6 — F₀․₅ по тематическим подгруппам',
    table(['Подгруппа', 'Метод', 'Всего', 'Группы', 'ЦБ', 'Не ЦБ',
           'F₀․₅', '95%-й интервал'], subgroup_rows),
    'Интервалы получены групповым бутстрепом. Прочерк означает отсутствие значения в агрегате.',
]
Path('build/generated/exp1-subgroups-table.md').write_text('\n\n'.join(subgroup_table) + '\n')

fig, ax=plt.subplots(figsize=(7,4.2),layout='constrained')
for i,(k,v) in enumerate(sorted(a['methods'].items(),key=lambda item:item[1]['metrics']['fbeta'][0])):
 p,l,h=v['metrics']['fbeta'];ax.errorbar(p,i,xerr=[[p-l],[h-p]],fmt='o',color='#173e54',capsize=3);ax.text(.70,i,names[k],ha='right',va='center')
ax.set(xlabel='F₀․₅ и 95%-й групповой бутстреп-интервал',yticks=[],xlim=(.69,.96));ax.grid(axis='x',alpha=.25)
fig.savefig('build/generated/exp1-fbeta.png',dpi=300)

# Keep method colors and markers consistent across the two comparison plots.
styles = {
    'all_cb': ('C0', 's'), 'tfidf_lr': ('C1', 'D'), 'encoder_lr': ('C2', 'o'),
    'llm_zero': ('C3', 'x'), 'llm_few': ('C4', '+'), 'llm_verify': ('C5', '^'),
    'cascade': ('C6', 'o'), 'hybrid': ('C7', 'v'),
    'cascade_first_stage': ('C8', 's'), 'cascade_verify_all': ('C9', '^'),
}

# Standalone logical API calls: one three-vote component for each LLM-only method.
fig, ax = plt.subplots(figsize=(7, 4.2), layout='constrained')
for method, result in a['methods'].items():
    if method in a.get('base_cost', {}):
        calls = a['base_cost'][method]['llm_calls']
    elif method in a.get('usage', {}).get('components', {}):
        calls = 3 * a['usage']['components'][method]['scored']
    elif 'logical_calls_if_executed_separately' in result:
        calls = result['logical_calls_if_executed_separately']
    else:
        continue
    color, marker = styles[method]
    ax.plot(calls, result['metrics']['fbeta'][0], marker=marker, color=color,
            linestyle='none', markerfacecolor='none', markersize=8, label=names[method])
ax.set(xlabel='Логические вызовы API при самостоятельном применении', ylabel='F₀․₅')
ax.grid(alpha=0.25)
if ax.has_data():
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1), ncols=3, fontsize=9)
    fig.savefig('build/generated/exp1-quality-cost.png', dpi=300)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7, 4.2), layout='constrained', sharex=True)
for method, scenarios in a['three_outcomes'].items():
    ordered = sorted(scenarios, key=lambda scenario: scenario['automatic_share'])
    coverage = [scenario['automatic_share'] for scenario in ordered]
    for ax, metric in zip(axes, ('precision_keep', 'cb_share_cut')):
        scores = [scenario[metric] for scenario in ordered]
        color, marker = styles[method]
        ax.plot(coverage, scores, marker=marker, color=color, linestyle='none',
                markerfacecolor='none', markersize=8, label=names[method])
for ax, label in zip(axes, ('Точность оставленных', 'Доля ЦБ среди отсечённых')):
    ax.set(xlabel='Доля автоматических решений', ylabel=label, ylim=(0, 1.05))
    ax.grid(alpha=0.25)
handles, labels = axes[0].get_legend_handles_labels()
if handles:
    fig.legend(handles, labels, loc='outside upper center', ncols=3, fontsize=9)
    fig.savefig('build/generated/exp3-coverage-quality.png', dpi=300)
plt.close(fig)
