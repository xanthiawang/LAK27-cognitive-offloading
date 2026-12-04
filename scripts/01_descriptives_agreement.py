"""Descriptive results, agreement with the human coders, misclassification correction, transitions, early prediction,
grade regressions, and the data file for the multilevel models.

Run from the repository root:  python scripts/01_descriptives_agreement.py
Writes results/descriptives_agreement.json and results/model_data.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
res = {}


def log(k, v):
    res[k] = v
    print(k, json.dumps(v, ensure_ascii=False, default=str), flush=True)


def load(name):
    p = ROOT / 'data' / name
    if not p.exists():
        raise FileNotFoundError('Required data file not found: ' + str(p))
    return pd.read_csv(p)


ann = load('turn_codes.csv').sort_values(['conversation_id', 'turn_number']).reset_index(drop=True)
gold = load('human_consensus_codes.csv')
panel = load('student_assignment_panel.csv')
A = ['a' + str(i) for i in range(1, 8)]

ann['pos'] = ann.groupby('conversation_id').cumcount() + 1
ann['co'] = ann.allef_code.str.startswith('CO').astype(int)
ann['topic'] = ann.allef_code.ne('OT')
on = ann[ann.topic]

# Sample and prevalence
log('sample', {'turns': len(ann), 'conversations': ann.conversation_id.nunique(), 'students': ann.student_id.nunique()})
log('code_counts', ann.allef_code.value_counts().to_dict())
log('offloading_share', {'all_turns': ann.co.mean(), 'on_topic': on.co.mean(),
                         'first_turn_on_topic': on.loc[on.pos == 1, 'co'].mean(), 'later_on_topic': on.loc[on.pos > 1, 'co'].mean()})
for c in ['CO3', 'CO1']:
    log(f'{c}_share_on_topic', {'all': on.allef_code.eq(c).mean(), 'first': on.loc[on.pos == 1, 'allef_code'].eq(c).mean(),
                                'later': on.loc[on.pos > 1, 'allef_code'].eq(c).mean()})
bands = [(1, 1, '1'), (2, 3, '2-3'), (4, 7, '4-7'), (8, 15, '8-15'), (16, 10**6, '16+')]
log('code_share_by_position_on_topic', {n: {'n': int(((on.pos >= lo) & (on.pos <= hi)).sum()),
                                            **{c: float(on.loc[(on.pos >= lo) & (on.pos <= hi), 'allef_code'].eq(c).mean())
                                               for c in ['CO1', 'CO2', 'CO3', 'AL1', 'AL2', 'AL4', 'AL5']}} for lo, hi, n in bands})
log('assignment_profiles_on_topic', {a: {'turns': int((on.course == a).sum()), 'offloading': float(on.loc[on.course == a, 'co'].mean()),
                                         **{c: float(on.loc[on.course == a, 'allef_code'].eq(c).mean()) for c in ['CO3', 'CO1']}} for a in A})
sub = ann[ann.course.isin(A)]
chi, p, df, _ = chi2_contingency(pd.crosstab(sub.course, sub.co))
log('assignment_chi_square', {'chi': chi, 'df': df, 'p': p, 'V': float(np.sqrt(chi / len(sub)))})

# Agreement with the human consensus (8 codes after merging AL3 into AL5 and CO4 into CO3; state = CO / AL / OT)
conv8 = lambda x: x.replace({'AL3': 'AL5', 'CO4': 'CO3'})
state = lambda x: pd.Series(np.where(x.str.startswith('CO'), 'CO', np.where(x.str.startswith('AL'), 'AL', 'OT')), index=x.index)
gold['human'] = conv8(gold.consensus_code)
gold['hs'] = state(gold.human)
w, s = conv8(gold.coder_1_code), conv8(gold.coder_2_code)
log('human_interrater', {'n': len(gold), 'raw_kappa': cohen_kappa_score(gold.coder_1_code, gold.coder_2_code),
                         'eight_kappa': cohen_kappa_score(w, s), 'state_kappa': cohen_kappa_score(state(w), state(s))})
m = gold.merge(ann[['conversation_id', 'turn_number', 'allef_code']], left_on=['conversation_id', 'code_file_turn_number'],
               right_on=['conversation_id', 'turn_number'], how='inner').rename(columns={'allef_code': 'ann_code'})
m['ms'] = state(m.ann_code)


def rates(d):
    co, al = d[d.hs == 'CO'], d[d.hs == 'AL']
    return {'n': len(d), 'eight_acc': float(d.human.eq(d.ann_code).mean()), 'eight_kappa': float(cohen_kappa_score(d.human, d.ann_code)),
            'state_acc': float(d.hs.eq(d.ms).mean()), 'state_kappa': float(cohen_kappa_score(d.hs, d.ms)),
            'Se': float(co.ms.eq('CO').mean()), 'FPR': float(al.ms.eq('CO').mean())}


p_obs = float(on.co.mean())
for tag, d in [('all_matched', m), ('outside_development', m[m.partition != 'dev'])] + [(f'partition_{k}', g) for k, g in m.groupby('partition')]:
    r = rates(d)
    r['corrected_share'] = (p_obs - r['FPR']) / (r['Se'] - r['FPR'])
    log('agreement_' + tag, r)
big = m[m.partition == 'holdout'].groupby('conversation_id').size().idxmax()
log('agreement_largest_heldout_conversation', {'inside': rates(m[m.conversation_id == big]), 'all_other_turns': rates(m[m.conversation_id != big])})
for c in ['CO3', 'CO1']:
    h, a = m.human.eq(c), m.ann_code.eq(c)
    log(f'{c}_vs_rest', {'kappa': float(cohen_kappa_score(h, a)), 'Se': float(a[h].mean()), 'FPR': float(a[~h].mean()), 'n_human': int(h.sum())})
log('gold_eight_code_counts', gold.human.value_counts().to_dict())

# Turn-to-turn transitions (on-topic pairs within a conversation)
nxt = ann.groupby('conversation_id').allef_code.shift(-1)
pairs = ann[ann.topic & nxt.notna() & nxt.ne('OT')].copy()
pairs['nextco'] = nxt[pairs.index].str.startswith('CO').astype(int)
ct = pd.crosstab(pairs.co, pairs.nextco)
a_, b_, c_, d_ = [int(ct.loc[x, y]) for x, y in [(0, 0), (0, 1), (1, 0), (1, 1)]]
log('transitions', {'n': len(pairs), 'P_CO_to_CO': d_ / (c_ + d_), 'P_AL_to_AL': a_ / (a_ + b_), 'OR': a_ * d_ / (b_ * c_)})

# Early prediction: share of offloading in the first k turns vs later share > .6
groups = list(ann.groupby('conversation_id', sort=False))
early = {}
for k in [3, 5, 10]:
    v = [(g.co.iloc[:k].mean(), g.co.iloc[k:].mean() > .6) for _, g in groups if len(g) >= k + 3]
    early[str(k)] = {'n': len(v), 'auc': float(roc_auc_score([x[1] for x in v], [x[0] for x in v]))}
log('early_auc', early)

# Grades (exploratory), standard errors clustered by student
for tag, formula, data in [('student_FE', 'grade ~ co_ratio + C(student_id)', panel),
                           ('student_assignment_FE', 'grade ~ co_ratio + C(student_id) + C(assignment)', panel)]:
    fit = smf.ols(formula, data=data).fit(cov_type='cluster', cov_kwds={'groups': data.student_id})
    log('grade_' + tag, {'n': len(data), 'b': fit.params['co_ratio'], 'se': fit.bse['co_ratio'], 'p': fit.pvalues['co_ratio']})

# Data for the multilevel models (scripts/02_multilevel_models.R)
v = ann[ann.topic & ann.course.isin(A)].copy()
v['student_assignment'] = v.student_id + '_' + v.course
v['first'] = (v.pos == 1).astype(int)
v['logpos'] = np.where(v.pos > 1, np.log2(v.pos) - 1, 0)
v['co3'] = v.allef_code.eq('CO3').astype(int)
v['co1'] = v.allef_code.eq('CO1').astype(int)
v[['co', 'co3', 'co1', 'student_id', 'student_assignment', 'conversation_id', 'course', 'semester', 'pos', 'first', 'logpos']].to_csv(OUT / 'model_data.csv', index=False)
log('model_sample', {'n': len(v), 'conversations': v.conversation_id.nunique(), 'students': v.student_id.nunique()})
(OUT / 'descriptives_agreement.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
