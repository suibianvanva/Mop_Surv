import pandas as pd
import numpy as np
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed
import time

df_with_protein_train = pd.read_csv("/public/home/hongpengsun/out/all/train_with_mors_impute.csv")
df_with_protein_test = pd.read_csv("/public/home/hongpengsun/out/all/test_with_mors_impute.csv")

clinical_cols = [
    'Age', 'Sex', 'BMI', 'SBP', 'Smoke',
    'Prevalent_T2D', 'T2D_FH',
    'BP_Medication', 'Total_Cholesterol', 'HDL_Cholesterol'
]

outcomes = {
    'MACE': {'time': 'MACE_time', 'event': 'MACE', 'risk': 'Risk_MACE'},
    'Heart_Failure': {'time': 'Heart_Failure_time', 'event': 'Heart_Failure', 'risk': 'Risk_Heart_Failure'},
    'CHD': {'time': 'CHD_time', 'event': 'CHD', 'risk': 'Risk_CHD'},
    'PAD': {'time': 'PAD_time', 'event': 'PAD', 'risk': 'Risk_PAD'},
    'AF': {'time': 'Atrial_Fibrillation_time', 'event': 'Atrial_Fibrillation', 'risk': 'Risk_Atrial_Fibrillation'},
    'T2D': {'time': 'T2D_time', 'event': 'T2D', 'risk': 'Risk_T2D'}
}

def calc_nri_idi(y_event_at_t, p_old, p_new):
    if len(np.unique(y_event_at_t)) < 2: return np.nan, np.nan
    event_mask = (y_event_at_t == 1)
    nonevent_mask = (y_event_at_t == 0)
    idi = (p_new[event_mask].mean() - p_old[event_mask].mean()) - (
                p_new[nonevent_mask].mean() - p_old[nonevent_mask].mean())
    up_event = (p_new[event_mask] > p_old[event_mask]).mean()
    down_event = (p_new[event_mask] < p_old[event_mask]).mean()
    down_nonevent = (p_new[nonevent_mask] < p_old[nonevent_mask]).mean()
    up_nonevent = (p_new[nonevent_mask] > p_old[nonevent_mask]).mean()
    nri = (up_event - down_event) + (down_nonevent - up_nonevent)
    return nri, idi

def calc_auc_at_t(times, events, probs, t):
    is_case = (times <= t) & (events == 1)
    is_control = (times > t)
    valid_mask = is_case | is_control
    if not any(is_case) or not any(is_control): return np.nan
    return roc_auc_score(is_case[valid_mask].astype(int), probs[valid_mask])

def bootstrap_task(i, times, events, score_base, score_full, risk_base, risk_full, t_eval):
    n = len(times)
    idx = np.random.choice(n, n, replace=True)
    t_boot = times[idx]
    e_boot = events[idx]
    if np.sum(e_boot) < 5: return None

    try:
        c_base = concordance_index(t_boot, -score_base[idx], e_boot)
        c_full = concordance_index(t_boot, -score_full[idx], e_boot)

        auc_base = calc_auc_at_t(t_boot, e_boot, risk_base[idx], t_eval)
        auc_full = calc_auc_at_t(t_boot, e_boot, risk_full[idx], t_eval)

        is_case = (t_boot <= t_eval) & (e_boot == 1)
        is_control = (t_boot > t_eval)
        valid_mask = is_case | is_control
        nri, idi = calc_nri_idi(is_case[valid_mask].astype(int), risk_base[idx][valid_mask], risk_full[idx][valid_mask])

        return {
            "C_Base": c_base, "C_Full": c_full, "Delta_C": c_full - c_base,
            "AUC_Base": auc_base, "AUC_Full": auc_full, "Delta_AUC": auc_full - auc_base,
            "NRI": nri, "IDI": idi
        }
    except:
        return None

def evaluate_outcome(train_df, test_df, outcome_name, cfg, t_eval_years=[5, 10], n_boot=2000):

    time_col = cfg["time"]
    event_col = cfg["event"]
    risk_col = cfg["risk"]

    train = train_df[train_df[time_col] > 0].copy()
    test = test_df[test_df[time_col] > 0].copy()

    valid_clinical_cols = []
    for col in clinical_cols:
        if train[col].std() > 1e-6:
            valid_clinical_cols.append(col)
        else:

    mu, sd = train[risk_col].mean(), train[risk_col].std()
    train["AI_z"] = (train[risk_col] - mu) / sd
    test["AI_z"] = (test[risk_col] - mu) / sd

    cph_base = CoxPHFitter()
    try:
        cph_base.fit(train[[time_col, event_col] + valid_clinical_cols], duration_col=time_col, event_col=event_col)
    except Exception as e:
        return pd.DataFrame()

    cph_full = CoxPHFitter()
    try:
        cph_full.fit(train[[time_col, event_col, "AI_z"] + valid_clinical_cols], duration_col=time_col,
                     event_col=event_col)
    except Exception as e:
        return pd.DataFrame()

    score_base = cph_base.predict_partial_hazard(test).values
    score_full = cph_full.predict_partial_hazard(test).values

    times_test = test[time_col].values
    events_test = test[event_col].values

    results_summary = []

    for t in t_eval_years:
        try:
            surv_base = cph_base.predict_survival_function(test, times=[t]).T[t].values
            surv_full = cph_full.predict_survival_function(test, times=[t]).T[t].values
            risk_base = 1 - surv_base
            risk_full = 1 - surv_full
        except:
            continue

        boot_results = Parallel(n_jobs=-1)(
            delayed(bootstrap_task)(
                i, times_test, events_test,
                score_base, score_full,
                risk_base, risk_full,
                t
            ) for i in range(n_boot)
        )

        boot_results = [r for r in boot_results if r is not None]
        if not boot_results: continue

        df_boot = pd.DataFrame(boot_results)
        row = {'Outcome': outcome_name, 'Time_Horizon': t}
        for metric in df_boot.columns:
            mean_val = df_boot[metric].mean()
            low, high = np.percentile(df_boot[metric], [2.5, 97.5])
            row[metric] = f"{mean_val:.3f} ({low:.3f}-{high:.3f})"
        results_summary.append(row)

    return pd.DataFrame(results_summary)

all_metrics = []

for name, config in outcomes.items():
    if name == 'T2D':
        tr = df_with_protein_train[df_with_protein_train['Prevalent_T2D'] == 0]
        te = df_with_protein_test[df_with_protein_test['Prevalent_T2D'] == 0]
    else:
        tr = df_with_protein_train
        te = df_with_protein_test

    res_df = evaluate_outcome(tr, te, name, config)
    all_metrics.append(res_df)

final_table = pd.concat(all_metrics)
final_table.to_csv("Final_Validation_Metrics_ALL.csv", index=False)