# Cognitive offloading in student–AI dialogue: data and code for the LAK27 / JLA paper

This repository accompanies

> Wang, Z., & Xiao, F. (2027). Cognitive offloading in student–AI dialogue varies more within students than between them: A multilevel and temporal learning analytics study. *Journal of Learning Analytics* (LAK27 special section).

The analysis is a secondary analysis of the public StudyChat dataset (McNichols et al., 2026; CC BY 4.0). Conversation and student identifiers are the pseudonymous identifiers released with StudyChat. No new data were collected.

## Contents

| Path | What it is |
|---|---|
| `data/turn_codes.csv` | The turn-level code file. One row per student turn, 16,851 turns. Columns are the StudyChat conversation and student identifiers, semester, assignment, the turn number in the code file, the code assigned by the language model, its stated confidence and its one-sentence reason. |
| `data/human_consensus_codes.csv` | The 320 human-coded turns. Codes of the two coders, the adjudicated consensus code, the prompt-development partition (dev, cal, holdout) and the turn number of the matching row in `turn_codes.csv` (319 of 320 turns matched). |
| `data/student_assignment_panel.csv` | Offloading shares per student and assignment, with the assignment grades released with StudyChat. |
| `prompt/coding_prompt_v2.2.md` | The complete coding prompt (codebook v2.2) used for the full corpus with temperature 0. |
| `scripts/01_descriptives_agreement.py` | Prevalence, code shares by position and assignment, agreement with the human coders, misclassification correction, transitions, early prediction and grade regressions. Writes `results/descriptives_agreement.json` and `results/model_data.csv`. |
| `scripts/02_multilevel_models.R` | Three-level logistic models for the combined state, task outsourcing (CO3) and direct answer seeking (CO1). Writes to standard output; the archived run is `results/multilevel_models.txt`. |

## Codes

Offloading codes: CO1 direct answer seeking, CO2 shallow response, CO3 task outsourcing. Agentic engagement codes: AL1 request explanation, AL2 self-monitoring, AL4 knowledge integration, AL5 strategic prompting. OT marks off-topic turns. In the human-coded sample AL3 is merged into AL5 and CO4 into CO3 before agreement is computed, as described in the paper.

## Running

```bash
pip install pandas numpy scipy scikit-learn statsmodels
python scripts/01_descriptives_agreement.py
Rscript scripts/02_multilevel_models.R > results/multilevel_models.txt
```

The R script needs `lme4`. The archived outputs in `results/` were produced with Python 3.12 and R 4.x; `results/multilevel_models.txt` ends with the session information.

## Licence

Code is released under the MIT licence. The data files are derived from StudyChat and are released under CC BY 4.0; please cite both StudyChat and the paper when you use them.
