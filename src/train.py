import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from typing import Optional, List, Any, Dict, Tuple

class SurvivalDataset(Dataset):
    def __init__(self,
                 csv_path: str,
                 time_columns: List[str],
                 event_columns: List[str],
                 modalities_config: Dict[str, List[str]]):
        super().__init__()

        self.df = pd.read_csv(csv_path)
        self.time_columns = time_columns
        self.event_columns = event_columns
        self.modalities_config = modalities_config

        self.data = {}
        for mod_name, cols in modalities_config.items():
            self.data[mod_name] = self.df[cols].values.astype(np.float32)
        assert len(self.time_columns) == len(self.event_columns)
        self.num_outcomes = len(self.time_columns)

        self.event_data = self.df[self.event_columns].values.astype(np.int64)
        self.time_data = self.df[self.time_columns].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx) -> Tuple[Dict[str, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        modalities_dict = {}
        for mod_name, data in self.data.items():
            modalities_dict[mod_name] = torch.from_numpy(data[idx])

        time = torch.tensor(self.time_data[idx], dtype=torch.float32)
        event = torch.tensor(self.event_data[idx], dtype=torch.long)

        return modalities_dict, (time, event)

import torch
import torch.nn as nn
import torch
import torch.nn as nn

class CoxPHLoss(nn.Module):
    def __init__(self, average: bool = True):
        super().__init__()
        self.average = average

    def forward(self,
                risk_scores: torch.Tensor,
                durations: torch.Tensor,
                events: torch.Tensor) -> torch.Tensor:

        num_events = events.sum()

        if num_events == 0:
            return torch.tensor(0.0, device=risk_scores.device, requires_grad=True)

        sort_idx = torch.argsort(durations, descending=True)

        durations_sorted = durations[sort_idx]
        events_sorted = events[sort_idx]
        risk_scores_sorted = risk_scores[sort_idx]
        risk_max = torch.max(risk_scores_sorted)
        risk_scores_stable = risk_scores_sorted - risk_max
        risk_exp = torch.exp(risk_scores_stable)
        risk_sum_desc = torch.cumsum(risk_exp, dim=0)
        epsilon_log = 1e-7
        log_risk_sum = torch.log(risk_sum_desc + epsilon_log)
        event_mask = (events_sorted == 1)
        log_risk_sum_events = log_risk_sum[event_mask]
        risk_scores_events = risk_scores_stable[event_mask]
        total_loss = (log_risk_sum_events - risk_scores_events).sum()

        if self.average:
            return total_loss / num_events
        else:
            return total_loss

class MultiOutcomeCoxLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, risk_scores, times, events):

        risk_scores = risk_scores.float()
        times = times.float()
        events = events.float()

        loss = 0.0
        num_outcomes = risk_scores.shape[1]

        for i in range(num_outcomes):
            risk = risk_scores[:, i]
            time = times[:, i]
            event = events[:, i]

            sorted_idx = torch.argsort(time, descending=True)
            risk_sorted = risk[sorted_idx]
            event_sorted = event[sorted_idx]

            risk_max = risk_sorted.max().detach()
            risk_stable = risk_sorted - risk_max

            exp_risk = torch.exp(risk_stable)
            cumsum_exp = torch.cumsum(exp_risk, dim=0)
            log_cumsum_exp = torch.log(cumsum_exp + 1e-8) + risk_max

            current_loss = - (risk_sorted - log_cumsum_exp)

            num_events = event_sorted.sum()
            if num_events > 0:
                loss += (current_loss * event_sorted).sum() / num_events

        return loss / num_outcomes

import warnings

warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Tuple, Optional, List, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast

class GumbelFeatureSelector(nn.Module):
    def __init__(self, num_features, tau=1.0):
        super().__init__()
        self.num_features = num_features
        self.tau = tau
        self.feature_logits = nn.Parameter(torch.zeros(1, num_features) * 0.5)

    def forward(self, x):
        self.feature_logits.data.clamp_(min=-10.0, max=10.0)
        logits = torch.stack([
            torch.zeros_like(self.feature_logits),
            self.feature_logits
        ], dim=-1)

        with autocast(enabled=False):
            logits_f32 = logits.float()

            soft_probs = F.softmax(logits_f32, dim=-1)
            sparsity_loss = torch.mean(soft_probs[..., 1])

            if self.training:
                gates = F.gumbel_softmax(logits_f32, tau=self.tau, hard=True, dim=-1)
                selected_gate = gates[..., 1]
            else:
                probs = F.softmax(logits_f32, dim=-1)
                selected_gate = (probs[..., 1] > 0.5).float()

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
            nn.Linear(d_model * 4, d_model), nn.Dropout(dropout)
        )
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
            nn.LayerNorm(d_model),
            nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True),
        )
        self.cross_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        self.latent_transformer = nn.Sequential(
            *[SelfAttentionBlock(d_model, n_heads, dropout) for _ in range(num_latent_layers)]
        )

    def forward(self, query, key_value, key_padding_mask=None, need_weights=False):
        normed_query = self.cross_attn_ffn[0](query)
        attn_output, attn_weights = self.cross_attn_ffn[1](
            normed_query, key_value, key_value,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights
        )
        query = query + attn_output
        ffn_output = self.ffn(query)
        query = query + ffn_output

        query = self.latent_transformer(query)
        return query, attn_weights

class MultiModalPerceiverSurv(nn.Module):
    def __init__(self,
                 modalities_config: List[Dict[str, Any]],
                 num_outcomes: int,
                 d_model: int = 256,
                 n_heads: int = 8,
                 num_perceiver_blocks: int = 1,
                 num_latent_layers_per_block: int = 4,
                 dropout: float = 0.1,
                 gumbel_tau: float = 1.0):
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
            self.modality_embeds[name] = nn.Linear(1, d_model,bias=False)
            self.feature_id_embeds[name] = nn.Parameter(torch.randn(1, num_features, d_model) * 0.02)
            self.modality_queries[name] = nn.Parameter(torch.empty(1, num_queries, d_model))
            nn.init.trunc_normal_(self.modality_queries[name], std=0.02)
            self.modality_perceiver_blocks[name] = nn.ModuleList([
                PerceiverBlock(d_model, n_heads, num_latent_layers_per_block, dropout) for _ in
                range(num_perceiver_blocks)
            ])

        self.final_query = nn.Parameter(torch.randn(1, self.num_outcomes, d_model))
        self.fusion_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.fusion_norm = nn.LayerNorm(d_model)

        final_input_dim = d_model

        self.prediction_heads = nn.ModuleList()
        for _ in range(self.num_outcomes):
            head_mlp = nn.Sequential(
                nn.Linear(final_input_dim, d_model),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(d_model, 1)
            )
            self.prediction_heads.append(head_mlp)

    def forward(self,
                modalities_data: Dict[str, Optional[torch.Tensor]],
                return_attention: bool = False
                ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:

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
                    if return_attention:
                        diagnostics["gumbel_gates"][name] = gate_values
                else:
                    gated_data = processed_data
                    sparsity_loss = 0.0
                val_embed = self.modality_embeds[name](gated_data.unsqueeze(-1))

                id_embed = self.feature_id_embeds[name].expand(batch_size, -1, -1)

                embedded_data = val_embed + id_embed
                current_queries = self.modality_queries[name].expand(batch_size, -1, -1)
                for i, block in enumerate(self.modality_perceiver_blocks[name]):
                    current_queries, attn = block(
                        current_queries,
                        embedded_data,
                        key_padding_mask=stage1_mask,
                        need_weights=return_attention
                    )
                    if i == 0 and return_attention:
                        diagnostics["attention"][f"stage1_{name}_cross"] = attn

                summary_final = current_queries
                all_summaries.append(summary_final)

                all_stage2_masks.append(mask2_modality_missing.repeat(1, self.modality_queries[name].shape[1]))

        if all_summaries:
            summary_tokens = torch.cat(all_summaries, dim=1)
            mask2_summary = torch.cat(all_stage2_masks, dim=1)
            stage2_fusion_mask = mask2_summary
            b_final_query = self.final_query.expand(batch_size, -1, -1)

            attn_output, attn2_summary = self.fusion_cross_attn(
                query=b_final_query,
                key=summary_tokens,
                value=summary_tokens,
                key_padding_mask=stage2_fusion_mask,
                need_weights=return_attention
            )
            fused_representation = self.fusion_norm(b_final_query + attn_output)

            if return_attention:
                diagnostics["attention"]["stage2_fusion_cross"] = attn2_summary

            perceiver_output = fused_representation

        else:
            perceiver_output = torch.zeros(batch_size, self.num_outcomes, self.d_model,
                                           device=self.final_query.device)

        all_risk_scores = []
        for i, head in enumerate(self.prediction_heads):
            outcome_specific_output = perceiver_output[:, i, :]

            all_risk_scores.append(head(outcome_specific_output))

        risk_score = torch.cat(all_risk_scores, dim=1)

        avg_sparsity_loss = total_sparsity_loss / num_present_gumbel_modalities if num_present_gumbel_modalities > 0 else torch.tensor(0.0, device=self.final_query.device)
        return risk_score, avg_sparsity_loss, diagnostics

import warnings

warnings.filterwarnings('ignore')

import os
import pandas as pd
import numpy as np
import random
import torch
from typing import List, Dict, Any
from torch.utils.data import DataLoader
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

file_path = r"/public/home/hongpengsun/out/df_Omics_total_unimp.csv"
train_csv = "train_geo_processed_inner.csv"
val_csv = "val_geo_processed_inner.csv"
test_csv = "test_geo_processed_inner.csv"

time_cols = ['MACE_time', 'Heart_Failure_time', 'CHD_time', 'PAD_time', 'Atrial_Fibrillation_time', 'T2D_time']
event_cols = ['MACE', 'Heart_Failure', 'CHD', 'PAD', 'Atrial_Fibrillation', 'T2D']

prot_cols = pd.Index([])
metab_cols = pd.Index([])

if os.path.exists(train_csv) and os.path.exists(val_csv) and os.path.exists(test_csv):

    df_temp = pd.read_csv(file_path, nrows=0)
    df_inner_cols = df_temp.columns

    metab_cols = df_inner_cols[56:56 + 249]
    prot_cols = df_inner_cols[56 + 249 + 2:-1]

else:

    df_inner = pd.read_csv(file_path)

    if 'Assessment_Centre' not in df_inner.columns:
        raise ValueError("数据集中缺少 'Assessment_Centre' 列，无法进行地理划分！")

    test_centers = [11009, 11004, 11005, 11003, 11022, 11023]

    df_test_external = df_inner[df_inner['Assessment_Centre'].isin(test_centers)].copy()

    df_dev_total = df_inner[~df_inner['Assessment_Centre'].isin(test_centers)].copy()

    df_train, df_val = train_test_split(
        df_dev_total,
        test_size=0.1,
        random_state=seed,
        stratify=df_dev_total['Assessment_Centre']
    )

    prot_cols = df_inner.columns[56 + 249 + 2:-1]
    metab_cols = df_inner.columns[56:56 + 249]

    prot_scaler = StandardScaler()
    metab_scaler = StandardScaler()

    prot_scaler.fit(df_train[prot_cols])
    metab_scaler.fit(df_train[metab_cols])

    for df in [df_train, df_val, df_test_external]:
        df[prot_cols] = prot_scaler.transform(df[prot_cols])
        df[metab_cols] = metab_scaler.transform(df[metab_cols])

    df_train.to_csv(train_csv, index=False)
    df_val.to_csv(val_csv, index=False)
    df_test_external.to_csv(test_csv, index=False)

def run_training(
        model_config: List[Dict[str, Any]],
        dataset_config: Dict[str, List[str]],
        save_path: str,
        time_cols: List[str],
        event_cols: List[str],
        device: torch.device,

        num_epochs: int = 60,
        batch_size: int = 512,
        lr: float = 1e-4,
        lambda_sparse: float = 0.05
):
    train_dataset = SurvivalDataset(train_csv, time_cols, event_cols, dataset_config)
    val_dataset = SurvivalDataset(val_csv, time_cols, event_cols, dataset_config)

    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=16,
                              pin_memory=True,
                              persistent_workers=True,
                              prefetch_factor=2,
                              multiprocessing_context='fork')

    val_loader = DataLoader(val_dataset,
                            batch_size=batch_size,
                            shuffle=False,
                            num_workers=16,
                            pin_memory=True,
                            persistent_workers=True,
                            prefetch_factor=2,
                            multiprocessing_context='fork')

    model = MultiModalPerceiverSurv(
        modalities_config=model_config,
        num_outcomes=len(time_cols),
        d_model=256,
        n_heads=8,
        num_perceiver_blocks=2,
        num_latent_layers_per_block=4,
        dropout=0.2,
        gumbel_tau=2
    )

    model.to(device)

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        base_model = model.module
    else:
        base_model = model

    criterion = MultiOutcomeCoxLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=lr * 0.01)

    best_val_loss = float('inf')
    init_tau, min_tau = 2, 0.1
    anneal_rate = (min_tau / init_tau) ** (1 / num_epochs)

    for epoch in range(num_epochs):
        model.train()

        total_train_loss = 0.0
        total_train_cox_loss = 0.0
        total_train_sparse_loss = 0.0

        for batch in train_loader:
            modalities, (y_time, y_event) = batch
            for k in modalities.keys():
                modalities[k] = modalities[k].to(device)
            y_time, y_event = y_time.to(device), y_event.to(device)

            optimizer.zero_grad()

            risk_score, sparsity_loss_raw, diagnostics = model(modalities, return_attention=True)
            risk_score = torch.clamp(risk_score, min=-15, max=15)

            if torch.isnan(risk_score).any() or torch.isinf(risk_score).any():
                continue

            risk_score = risk_score.float()
            sparsity_loss_raw = sparsity_loss_raw.float()

            cox_loss = criterion(risk_score, y_time, y_event)
            sparse_loss_weighted = lambda_sparse * sparsity_loss_raw.mean()
            total_loss_batch = cox_loss + sparse_loss_weighted

            total_loss_batch.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)

            optimizer.step()

            total_train_loss += total_loss_batch.item()
            total_train_cox_loss += cox_loss.item()
            total_train_sparse_loss += sparse_loss_weighted.item()

        model.eval()
        total_val_loss = 0.0
        total_val_cox_loss = 0.0
        total_val_sparse_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                modalities, (y_time, y_event) = batch
                for k in modalities.keys():
                    modalities[k] = modalities[k].to(device)
                y_time, y_event = y_time.to(device), y_event.to(device)

                risk_score, sparsity_loss_raw, _ = model(modalities)
                risk_score = torch.clamp(risk_score, min=-30, max=30)
                if torch.isnan(risk_score).any() or torch.isinf(risk_score).any():
                    continue

                risk_score = risk_score.float()
                sparsity_loss_raw = sparsity_loss_raw.float()

                cox_loss_val = criterion(risk_score, y_time, y_event)
                sparse_loss_weighted_val = lambda_sparse * sparsity_loss_raw.mean()
                total_loss_batch_val = cox_loss_val + sparse_loss_weighted_val

                total_val_loss += total_loss_batch_val.item()
                total_val_cox_loss += cox_loss_val.item()
                total_val_sparse_loss += sparse_loss_weighted_val.item()

        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader)

        current_tau = init_tau
        if hasattr(base_model, 'modality_selectors') and len(base_model.modality_selectors) > 0:
            current_tau = next(iter(base_model.modality_selectors.values())).tau

        current_lr = optimizer.param_groups[0]['lr']

            f"Epoch [{epoch + 1}/{num_epochs}] | LR: {current_lr:.6f} | Tau: {current_tau:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(base_model.state_dict(), save_path)

        for name in base_model.modality_selectors:
            base_model.modality_selectors[name].tau = max(min_tau,
                                                          base_model.modality_selectors[name].tau * anneal_rate)

        scheduler.step()

def evaluate_model(
        model_config: List[Dict[str, Any]],
        dataset_config: Dict[str, List[str]],
        load_path: str,
        time_cols: List[str],
        event_cols: List[str],
        device: torch.device,
        batch_size: int = 512
):

    test_dataset = SurvivalDataset(test_csv, time_cols, event_cols, dataset_config)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=16, pin_memory=True,
                             persistent_workers=True)

    model_eval = MultiModalPerceiverSurv(
        modalities_config=model_config,
        num_outcomes=len(time_cols),
        d_model=256,
        n_heads=8,
        num_perceiver_blocks=2,
        num_latent_layers_per_block=4,
        dropout=0.2
    )

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model_eval)
        base_model = model.module
    else:
        model = model_eval
        base_model = model_eval

    base_model.load_state_dict(torch.load(load_path, map_location=device))
    model.to(device)

    def _extract_features(loader):
        model.eval()
        all_risk = []
        for batch in loader:
            modalities, _ = batch
            for k in modalities.keys():
                modalities[k] = modalities[k].to(device)
            with torch.no_grad():
                risk_score, _, _ = model(modalities)
            all_risk.append(risk_score.cpu().numpy())
        return np.concatenate(all_risk, axis=0)

    test_risk = _extract_features(test_loader)

    df_inner_test_eval = pd.read_csv(test_csv)

    results = {}

    for i, event_name in enumerate(event_cols):
        df_test_cox = pd.DataFrame({
            "risk_score": test_risk[:, i],
            "time": df_inner_test_eval[time_cols[i]],
            "event": df_inner_test_eval[event_cols[i]]
        })

        df_test_cox = df_test_cox.dropna()

        n_boot = 10
        c_indices = []
        rng = np.random.default_rng(seed)

        for _ in range(n_boot):
            sample_idx = rng.choice(len(df_test_cox), size=len(df_test_cox), replace=True)
            sample = df_test_cox.iloc[sample_idx]

            if sample["event"].sum() < 5:
                continue

            try:
                c_idx = concordance_index(
                    sample["time"],
                    -sample["risk_score"],
                    sample["event"]
                )
                c_indices.append(c_idx)
            except:
                continue

        if len(c_indices) > 0:
            results[event_name] = {
                "mean_cindex": np.median(c_indices),
                "ci_lower": np.percentile(c_indices, 2.5),
                "ci_upper": np.percentile(c_indices, 97.5)
            }
        else:
            results[event_name] = {"mean_cindex": 0, "ci_lower": 0, "ci_upper": 0}

    return results

if __name__ == "__main__":

    N_EPOCHS = 120

    results = {}

    ds_config_full = {
        "metabolomics": list(metab_cols),
        "proteomics": list(prot_cols)
    }

    model_config_full = [
        {"name": "metabolomics", "num_features": len(metab_cols), "num_queries": 32, "use_gumbel": True},
        {"name": "proteomics", "num_features": len(prot_cols), "num_queries": 128, "use_gumbel": True}
    ]

    save_path_full = "model_full_tau0.1_clap_1.pt"

    run_training(
        model_config=model_config_full,
        dataset_config=ds_config_full,
        save_path=save_path_full,
        time_cols=time_cols,
        event_cols=event_cols,
        device=device,
        num_epochs=N_EPOCHS
    )

    results = evaluate_model(
        model_config=model_config_full,
        dataset_config=ds_config_full,
        load_path=save_path_full,
        time_cols=time_cols,
        event_cols=event_cols,
        device=device
    )

    for i, event_name in enumerate(event_cols):
        if event_name in results:
            c = results[event_name]["mean_cindex"]
            ci_low = results[event_name]["ci_lower"]
            ci_high = results[event_name]["ci_upper"]
