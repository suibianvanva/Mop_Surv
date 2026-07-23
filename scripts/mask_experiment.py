

import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score
from typing import Dict, List, Any, Tuple, Optional
import warnings
import os

warnings.filterwarnings('ignore')

class GumbelFeatureSelector(nn.Module):
    def __init__(self, num_features, tau=1.0):
        super().__init__()
        self.num_features = num_features
        self.tau = tau
        self.feature_logits = nn.Parameter(torch.zeros(1, num_features))

    def forward(self, x):
        self.feature_logits.data.clamp_(min=-10.0, max=10.0)
        logits = torch.stack([torch.zeros_like(self.feature_logits), self.feature_logits], dim=-1)
        with torch.cuda.amp.autocast(enabled=False):
            logits_f32 = logits.float()
            soft_probs = F.softmax(logits_f32, dim=-1)
            sparsity_loss = torch.mean(soft_probs[..., 1])
            if self.training:
                gates = F.gumbel_softmax(logits_f32, tau=self.tau, hard=True, dim=-1)
                selected_gate = gates[..., 1]
            else:
                probs = F.softmax(logits_f32, dim=-1)
                selected_gate = (probs[..., 1] > 0.55).float()
        selected_gate = selected_gate.to(x.dtype)
        gated_x = x * selected_gate
        return gated_x, sparsity_loss, selected_gate

class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        attn_output, _ = self.self_attn(x, x, x)
        x = self.norm1(x + attn_output)
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        return x

class PerceiverBlock(nn.Module):
    def __init__(self, d_model, n_heads, num_latent_layers, dropout=0.1):
        super().__init__()
        self.cross_attn_ffn = nn.Sequential(
            nn.LayerNorm(d_model), nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True))
        self.cross_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model), nn.Dropout(dropout))
        self.latent_transformer = nn.Sequential(
            *[SelfAttentionBlock(d_model, n_heads, dropout) for _ in range(num_latent_layers)])

    def forward(self, query, key_value, key_padding_mask=None, need_weights=False):
        normed_query = self.cross_attn_ffn[0](query)
        attn_output, attn_weights = self.cross_attn_ffn[1](
            normed_query, key_value, key_value, key_padding_mask=key_padding_mask, need_weights=need_weights)
        query = query + attn_output
        ffn_output = self.ffn(query)
        query = query + ffn_output
        query = self.latent_transformer(query)
        return query, attn_weights

class MultiModalPerceiverSurv(nn.Module):
    def __init__(self, modalities_config, num_outcomes, d_model=256, n_heads=8,
                 num_perceiver_blocks=1, num_latent_layers_per_block=4, dropout=0.1, gumbel_tau=1.0):
        super().__init__()
        self.modalities_config = modalities_config
        self.d_model = d_model
        self.num_outcomes = num_outcomes
        self.feature_id_embeds = nn.ParameterDict()
        self.modality_embeds = nn.ModuleDict()
        self.modality_queries = nn.ParameterDict()
        self.modality_perceiver_blocks = nn.ModuleDict()
        self.modality_selectors = nn.ModuleDict()
        for mod_config in modalities_config:
            name = mod_config["name"]
            num_features = mod_config["num_features"]
            num_queries = mod_config["num_queries"]
            use_gumbel = mod_config.get("use_gumbel", True)
            if use_gumbel:
                self.modality_selectors[name] = GumbelFeatureSelector(num_features, tau=gumbel_tau)
            self.modality_embeds[name] = nn.Linear(1, d_model, bias=False)
            self.feature_id_embeds[name] = nn.Parameter(torch.randn(1, num_features, d_model) * 0.02)
            self.modality_queries[name] = nn.Parameter(torch.empty(1, num_queries, d_model))
            nn.init.trunc_normal_(self.modality_queries[name], std=0.02)
            self.modality_perceiver_blocks[name] = nn.ModuleList([
                PerceiverBlock(d_model, n_heads, num_latent_layers_per_block, dropout)
                for _ in range(num_perceiver_blocks)])
        self.final_query = nn.Parameter(torch.randn(1, self.num_outcomes, d_model))
        self.fusion_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.fusion_norm = nn.LayerNorm(d_model)
        self.prediction_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(0.1), nn.Linear(d_model, 1))
            for _ in range(self.num_outcomes)])

    def forward(self, modalities_data, return_attention=False):
        batch_size = -1
        for data in modalities_data.values():
            if data is not None:
                batch_size = data.shape[0]
                break
        if batch_size == -1:
            zero_risk = torch.zeros(0, self.num_outcomes, device=self.final_query.device)
            zero_loss = torch.tensor(0.0, device=self.final_query.device, requires_grad=True)
            return zero_risk, zero_loss, {"attention": {}, "gumbel_gates": {}}
        diagnostics = {"attention": {}, "gumbel_gates": {}}
        all_summaries = []
        all_stage2_masks = []
        total_sparsity_loss = torch.tensor(0.0, device=self.final_query.device)
        num_present_gumbel_modalities = 0
        for mod_config in self.modalities_config:
            name = mod_config["name"]
            data = modalities_data.get(name)
            if data is not None:
                mask1_internal_missing = torch.isnan(data)
                mask2_modality_missing = mask1_internal_missing.all(dim=1, keepdim=True)
                stage1_mask = mask1_internal_missing.masked_fill(mask2_modality_missing, False)
                processed_data = torch.nan_to_num(data)
                if name in self.modality_selectors:
                    gated_data, sparsity_loss, gate_values = self.modality_selectors[name](processed_data)
                    total_sparsity_loss += sparsity_loss
                    num_present_gumbel_modalities += 1
                else:
                    gated_data = processed_data
                val_embed = self.modality_embeds[name](gated_data.unsqueeze(-1))
                id_embed = self.feature_id_embeds[name].expand(batch_size, -1, -1)
                embedded_data = val_embed + id_embed
                current_queries = self.modality_queries[name].expand(batch_size, -1, -1)
                for i, block in enumerate(self.modality_perceiver_blocks[name]):
                    current_queries, attn = block(current_queries, embedded_data,
                                                  key_padding_mask=stage1_mask, need_weights=return_attention)
                all_summaries.append(current_queries)
                all_stage2_masks.append(mask2_modality_missing.repeat(1, self.modality_queries[name].shape[1]))
        if all_summaries:
            summary_tokens = torch.cat(all_summaries, dim=1)
            mask2_summary = torch.cat(all_stage2_masks, dim=1)
            b_final_query = self.final_query.expand(batch_size, -1, -1)
            attn_output, _ = self.fusion_cross_attn(
                query=b_final_query, key=summary_tokens, value=summary_tokens,
                key_padding_mask=mask2_summary, need_weights=False)
            fused_representation = self.fusion_norm(b_final_query + attn_output)
            perceiver_output = fused_representation
        else:
            perceiver_output = torch.zeros(batch_size, self.num_outcomes, self.d_model, device=self.final_query.device)
        all_risk_scores = []
        for i, head in enumerate(self.prediction_heads):
            all_risk_scores.append(head(perceiver_output[:, i, :]))
        risk_score = torch.cat(all_risk_scores, dim=1)
        return risk_score, total_sparsity_loss, diagnostics

TEST_CSV = "/public/home/hongpengsun/out/test_geo_processed_inner.csv"
MODEL_PATH = "/public/home/hongpengsun/out/model_full_geo_split.pt"
OUTPUT_CSV = "/public/home/hongpengsun/out/mask_experiment_results.csv"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

event_names = ['MACE', 'Heart_Failure', 'CHD', 'PAD', 'Atrial_Fibrillation', 'T2D']
time_cols = ['MACE_time', 'Heart_Failure_time', 'CHD_time', 'PAD_time', 'Atrial_Fibrillation_time', 'T2D_time']
event_cols = ['MACE', 'Heart_Failure', 'CHD', 'PAD', 'Atrial_Fibrillation', 'T2D']

clinical_cols = ['Age', 'Sex', 'BMI', 'SBP', 'Smoke', 'Prevalent_T2D', 'T2D_FH',
                 'BP_Medication', 'Total_Cholesterol', 'HDL_Cholesterol']

df_test = pd.read_csv(TEST_CSV)

all_cols = df_test.columns.tolist()

metab_cols = all_cols[56:56+249]
prot_cols = all_cols[56+249+2:-1]

has_meta = df_test[metab_cols].notna().any(axis=1)
has_prot = df_test[prot_cols].notna().any(axis=1)
mask_both = has_meta & has_prot

df_both = df_test[mask_both].copy().reset_index(drop=True)

model_config = [
    {"name": "metabolomics", "num_features": len(metab_cols), "num_queries": 32, "use_gumbel": True},
    {"name": "proteomics", "num_features": len(prot_cols), "num_queries": 128, "use_gumbel": True}
]
model = MultiModalPerceiverSurv(
    modalities_config=model_config, num_outcomes=len(event_cols),
    d_model=256, n_heads=8, num_perceiver_blocks=2,
    num_latent_layers_per_block=4, dropout=0.2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

BATCH_SIZE = 512

def run_inference(df, metab_cols, prot_cols, mask_condition):

    metab_data = df[metab_cols].values.astype(np.float32)
    prot_data = df[prot_cols].values.astype(np.float32)

    if mask_condition == 'mask_prot':
        prot_data[:] = np.nan
    elif mask_condition == 'mask_metab':
        metab_data[:] = np.nan

    all_risks = []
    for start in range(0, len(df), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(df))
        m_batch = torch.from_numpy(metab_data[start:end]).to(device)
        p_batch = torch.from_numpy(prot_data[start:end]).to(device)
        modalities = {"metabolomics": m_batch, "proteomics": p_batch}
        with torch.no_grad():
            risk_score, _, _ = model(modalities)
        all_risks.append(risk_score.cpu().numpy())
    return np.concatenate(all_risks, axis=0)

conditions = {
    'Both': None,
    'Mask_Prot': 'mask_prot',
    'Mask_Metab': 'mask_metab',
}

mors_scores = {}
for cond_name, cond_val in conditions.items():
    mask_type = cond_val if cond_val else 'none'
    risks = run_inference(df_both, list(metab_cols), list(prot_cols), mask_type)
    mors_scores[cond_name] = risks

eval_df = df_both[['n_eid_x'] + clinical_cols + time_cols + event_cols].copy()

for cond_name in conditions:
    for i, event in enumerate(event_names):
        eval_df[f'MORS_{event}_{cond_name}'] = mors_scores[cond_name][:, i]

for cond_name in conditions:
    for event in event_names:
        col = f'MORS_{event}_{cond_name}'
        mu, sd = eval_df[col].mean(), eval_df[col].std()
        if sd < 1e-8:
            sd = 1.0
        eval_df[f'{col}_z'] = (eval_df[col] - mu) / sd

T_EVAL = 10.0
N_BOOT = 1000
np.random.seed(42)

def calc_auc_at_t(times, events, probs, t):
    is_case = (times <= t) & (events == 1)
    is_control = times > t
    valid = is_case | is_control
    if valid.sum() < 10 or is_case[valid].sum() < 2 or is_control[valid].sum() < 2:
        return np.nan
    return roc_auc_score(is_case[valid].astype(int), probs[valid])

def bootstrap_eval(times, events, score_base, score_full, risk_base, risk_full, t_eval, n_boot=1000):
    n = len(times)
    t_arr = np.asarray(times)
    e_arr = np.asarray(events)
    sb = np.asarray(score_base)
    sf = np.asarray(score_full)
    rb = np.asarray(risk_base)
    rf = np.asarray(risk_full)
    c_base_list, c_full_list = [], []
    a_base_list, a_full_list = [], []
    for _ in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        t_b, e_b = t_arr[idx], e_arr[idx]
        if e_b.sum() < 5:
            continue
        try:
            c_base_list.append(concordance_index(t_b, -sb[idx], e_b))
            c_full_list.append(concordance_index(t_b, -sf[idx], e_b))
            is_case = (t_b <= t_eval) & (e_b == 1)
            is_ctrl = t_b > t_eval
            valid = is_case | is_ctrl
            if valid.sum() >= 10 and is_case[valid].sum() >= 2 and is_ctrl[valid].sum() >= 2:
                a_base_list.append(roc_auc_score(is_case[valid].astype(int), rb[idx][valid]))
                a_full_list.append(roc_auc_score(is_case[valid].astype(int), rf[idx][valid]))
        except:
            continue
    def ms(lst):
        return (np.mean(lst), np.percentile(lst, 2.5), np.percentile(lst, 97.5)) if lst else (np.nan, np.nan, np.nan)
    cb_m, cb_lo, cb_hi = ms(c_base_list)
    cf_m, cf_lo, cf_hi = ms(c_full_list)
    ab_m, ab_lo, ab_hi = ms(a_base_list)
    af_m, af_lo, af_hi = ms(a_full_list)
    return cb_m, cb_lo, cb_hi, cf_m, cf_lo, cf_hi, ab_m, ab_lo, ab_hi, af_m, af_lo, af_hi

results = []

for i, event_name in enumerate(event_names):
    time_col = time_cols[i]
    event_col = event_cols[i]

    data = eval_df[eval_df[time_col] > 0].copy()

    if event_name == 'T2D':
        data = data[data['Prevalent_T2D'] == 0]
        clin_active = [c for c in clinical_cols if c != 'Prevalent_T2D']
    else:
        clin_active = clinical_cols[:]

    for col in clin_active:
        if data[col].isna().any():
            fill_val = data[col].median()
            if pd.isna(fill_val):
                fill_val = 0
            data[col] = data[col].fillna(fill_val)

    clin_active = [c for c in clin_active if data[c].std() > 1e-6]

    if len(data) < 50 or data[event_col].sum() < 5:
        continue

    for cond_name in conditions:
        mors_z = f'MORS_{event_name}_{cond_name}_z'

        cph_base = CoxPHFitter(penalizer=0.1)
        cph_base.fit(data[[time_col, event_col] + clin_active],
                     duration_col=time_col, event_col=event_col)

        cph_full = CoxPHFitter(penalizer=0.1)
        cph_full.fit(data[[time_col, event_col, mors_z] + clin_active],
                     duration_col=time_col, event_col=event_col)

        score_base = cph_base.predict_partial_hazard(data).values
        score_full = cph_full.predict_partial_hazard(data).values

        surv_base = cph_base.predict_survival_function(data, times=[T_EVAL]).T[T_EVAL].values
        surv_full = cph_full.predict_survival_function(data, times=[T_EVAL]).T[T_EVAL].values
        risk_base = 1 - surv_base
        risk_full = 1 - surv_full

        cb_m, cb_lo, cb_hi, cf_m, cf_lo, cf_hi, ab_m, ab_lo, ab_hi, af_m, af_lo, af_hi = bootstrap_eval(
            data[time_col].values, data[event_col].values,
            score_base, score_full, risk_base, risk_full, T_EVAL, N_BOOT)

        delta_c = cf_m - cb_m
        delta_auc = af_m - ab_m

        results.append({
            'Outcome': event_name,
            'Condition': cond_name,
            'N_Test': len(data),
            'N_Events': int(data[event_col].sum()),
            'C_base': f"{cb_m:.4f} ({cb_lo:.4f}-{cb_hi:.4f})",
            'C_full': f"{cf_m:.4f} ({cf_lo:.4f}-{cf_hi:.4f})",
            'Delta_C': f"{delta_c:+.4f}",
            'AUC_base': f"{ab_m:.4f} ({ab_lo:.4f}-{ab_hi:.4f})",
            'AUC_full': f"{af_m:.4f} ({af_lo:.4f}-{af_hi:.4f})",
            'Delta_AUC': f"{delta_auc:+.4f}",
            'C_base_mean': cb_m, 'C_base_lo': cb_lo, 'C_base_hi': cb_hi,
            'C_full_mean': cf_m, 'C_full_lo': cf_lo, 'C_full_hi': cf_hi,
            'AUC_base_mean': ab_m, 'AUC_base_lo': ab_lo, 'AUC_base_hi': ab_hi,
            'AUC_full_mean': af_m, 'AUC_full_lo': af_lo, 'AUC_full_hi': af_hi,
            'Delta_C_mean': delta_c, 'Delta_AUC_mean': delta_auc,
        })

results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_CSV, index=False)

for _, row in results_df.iterrows():
    nevt = f"{row['N_Test']} ({row['N_Events']})"

for _, row in results_df.iterrows():
    if row['Condition'] == 'Both':
