"""RNA–molecule affinity prediction with masked references and adaptive fusion."""

from __future__ import annotations

import math

import torch
from torch import nn

from .donors import DonorPlan
from .local import LocalModel
from .utils.dataset import CachedGraphs
from .utils.relation_transfer import PairRelationTopology


class ReGRAv2(nn.Module):
    def __init__(
        self,
        prior_dim: int,
        rna_prior_dim: int,
        rna_cls_dim: int | None,
        molecule_cls_dim: int | None,
        mean_pKd: float,
        std_pKd: float,
        config: dict,
    ) -> None:
        super().__init__()
        full_settings = {
            "relation_rounds": 1,
            "relation_edge_gate": True,
            "donor_relation_context": True,
            "mask_query_relations": True,
            "mode_aware_gate": True,
            "rna_cls": True,
            "molecule_cls": True,
        }
        for name, required in full_settings.items():
            if config.get(name, required) != required:
                raise ValueError(f"Full ReGRA requires {name}={required}")
        hidden = int(config["hidden_dim"])
        dropout = float(config["dropout"])
        self.donor_reliability_reference_k = 10.0
        self.local = LocalModel(
            prior_dim=prior_dim,
            hidden=hidden,
            dropout=dropout,
            rna_prior_dim=rna_prior_dim,
            rna_cls_dim=rna_cls_dim,
            molecule_cls_dim=molecule_cls_dim,
            rna_gine_layers=int(config["rna_gine_layers"]),
            molecule_gine_layers=int(config["molecule_gine_layers"]),
            rna_prior_projection_dim=int(config["rna_prior_projection_dim"]),
            rna_base_embedding_dim=int(config["rna_base_embedding_dim"]),
            rna_context_embedding_dim=int(config["rna_context_embedding_dim"]),
            gine_mlp_expansion=float(config["gine_mlp_expansion"]),
        )
        self.register_buffer("mean_pKd", torch.tensor(float(mean_pKd)))
        self.register_buffer("std_pKd", torch.tensor(max(float(std_pKd), 1e-6)))
        self.rna_message = nn.Linear(hidden, hidden, bias=False)
        self.ligand_message = nn.Linear(hidden, hidden, bias=False)
        self.edge_gate = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.edge_gate[-1].weight)
        nn.init.zeros_(self.edge_gate[-1].bias)
        self.rna_relation_norm = nn.LayerNorm(hidden)
        self.ligand_relation_norm = nn.LayerNorm(hidden)
        self.donor_encoder = nn.Sequential(
            nn.Linear(4 * hidden + 1, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.query_key = nn.Linear(2 * hidden, hidden)
        self.donor_key = nn.Linear(hidden, hidden)
        self.head = nn.Sequential(
            nn.Linear(3 * hidden, int(config["head_hidden_dim"])),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(config["head_hidden_dim"]), 1),
        )
        self.gate = nn.Sequential(
            nn.Linear(3 * hidden + 8, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.gate_rna_norm = nn.LayerNorm(hidden)
        self.gate_ligand_norm = nn.LayerNorm(hidden)
        self.gate_context_norm = nn.LayerNorm(hidden)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def encode(self, graphs: CachedGraphs) -> tuple[torch.Tensor, torch.Tensor]:
        return self.local.rna(graphs.rna_batch), self.local.molecule(graphs.ligand_batch)

    def _donor_relation_state(
        self,
        encoded: tuple[torch.Tensor, torch.Tensor],
        topology: PairRelationTopology,
        plan: DonorPlan,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Aggregate one-hop messages after masking each query's hidden edges."""
        if topology.edge_pKd is None:
            raise ValueError("Relation edge gates require training-edge pKd")
        rna, ligand = encoded
        rna_nodes = torch.cat(
            (rna[topology.rna_content_index], rna.new_zeros((1, rna.shape[-1]))), dim=0
        )
        ligand_nodes = torch.cat(
            (ligand[topology.ligand_content_index], ligand.new_zeros((1, ligand.shape[-1]))),
            dim=0,
        )
        rna_msg = self.rna_message(rna_nodes)
        ligand_msg = self.ligand_message(ligand_nodes)
        adj = topology.adjacency
        edge_y = (topology.edge_pKd - self.mean_pKd) / self.std_pKd
        edge_weight = 2 * torch.sigmoid(self.edge_gate(edge_y[:, None]).flatten())
        weighted_adj = torch.zeros_like(adj)
        weighted_adj.index_put_(
            (topology.edge_rna, topology.edge_ligand), edge_weight, accumulate=True
        )
        rna_sum = weighted_adj @ ligand_msg
        ligand_sum = weighted_adj.T @ rna_msg
        rna_degree = adj.sum(dim=1)
        ligand_degree = adj.sum(dim=0)
        dr = topology.edge_rna[plan.edge]
        dl = topology.edge_ligand[plan.edge]
        qr, ql = plan.query_rna_node[:, None], plan.query_ligand_node[:, None]
        mode = plan.mode[:, None]
        hidden_rna = (mode == 1) | (mode == 3)
        hidden_ligand = (mode == 2) | (mode == 3)
        exact = mode == 0

        remove_from_rna = adj[dr, ql] * (hidden_ligand | (exact & (dr == qr)))
        remove_from_ligand = adj[qr, dl] * (hidden_rna | (exact & (dl == ql)))
        remove_rna_message = weighted_adj[dr, ql] * (hidden_ligand | (exact & (dr == qr)))
        remove_ligand_message = weighted_adj[qr, dl] * (hidden_rna | (exact & (dl == ql)))
        rna_count = rna_degree[dr] - remove_from_rna
        ligand_count = ligand_degree[dl] - remove_from_ligand
        rna_mean = (
            rna_sum[dr] - remove_rna_message[..., None] * ligand_msg[ql]
        ) / rna_count.clamp_min(1)[..., None]
        ligand_mean = (
            ligand_sum[dl] - remove_ligand_message[..., None] * rna_msg[qr]
        ) / ligand_count.clamp_min(1)[..., None]
        rna_delta = self.rna_relation_norm(torch.nn.functional.gelu(rna_mean))
        ligand_delta = self.ligand_relation_norm(torch.nn.functional.gelu(ligand_mean))
        return (
            rna_delta * (rna_count > 0)[..., None],
            ligand_delta * (ligand_count > 0)[..., None],
        )

    def predict(
        self,
        encoded: tuple[torch.Tensor, torch.Tensor],
        rna_index: torch.Tensor,
        ligand_index: torch.Tensor,
        topology: PairRelationTopology,
        plan: DonorPlan,
        *,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor]:
        if topology.edge_pKd is None:
            raise ValueError("Training-bank pKd is required for donor-edge memory")
        rna, ligand = encoded
        query = torch.cat((rna[rna_index], ligand[ligand_index]), dim=-1)
        dr = topology.edge_rna[plan.edge]
        dl = topology.edge_ligand[plan.edge]
        donor_rna = rna[topology.rna_content_index[dr]]
        donor_ligand = ligand[topology.ligand_content_index[dl]]
        relation_state = self._donor_relation_state(encoded, topology, plan)
        donor_y = topology.edge_pKd[plan.edge]
        normalized_y = (donor_y - self.mean_pKd) / self.std_pKd
        valid = plan.weight > 0
        base = plan.base
        donor = self.donor_encoder(
            torch.cat((donor_rna, donor_ligand, *relation_state, normalized_y[..., None]), dim=-1)
        )
        query_key = self.query_key(query)
        donor_key = self.donor_key(donor)
        attention = (donor_key * query_key[:, None, :]).sum(dim=-1) / math.sqrt(donor.shape[-1])
        attention = attention + torch.log(plan.weight.clamp_min(1e-12))
        attention = attention.masked_fill(~valid, -1e9)
        attention = torch.softmax(attention, dim=1) * valid
        attention = attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
        context = (attention[..., None] * donor).sum(dim=1)
        joined = torch.cat((query, context), dim=-1)
        head_output = self.std_pKd * self.head(joined).flatten()
        learned = self.mean_pKd + head_output

        count = valid.sum(dim=1).to(query.dtype)
        label_mean = (plan.weight * normalized_y).sum(dim=1)
        label_var = (plan.weight * (normalized_y - label_mean[:, None]).square()).sum(dim=1)
        entropy = -(plan.weight * torch.log(plan.weight.clamp_min(1e-12))).sum(dim=1)
        reliability = torch.stack(
            (
                count / self.donor_reliability_reference_k,
                plan.weight.max(dim=1).values,
                entropy / math.log(self.donor_reliability_reference_k),
                label_var,
            ),
            dim=-1,
        )
        gate_input = torch.cat(
            (
                self.gate_rna_norm(rna[rna_index]),
                self.gate_ligand_norm(ligand[ligand_index]),
                self.gate_context_norm(context),
                reliability,
                torch.nn.functional.one_hot(plan.mode.long(), 4).to(query.dtype),
            ),
            dim=-1,
        )
        learned_weight = torch.sigmoid(self.gate(gate_input).flatten())
        prediction = learned_weight * learned + (1 - learned_weight) * base
        result = {
            "prediction": prediction,
            "learned": learned,
            "gate": learned_weight,
            "prior": base,
        }
        if return_attention:
            result["attention"] = attention
        return result

    def forward(
        self,
        graphs: CachedGraphs,
        rna_index: torch.Tensor,
        ligand_index: torch.Tensor,
        topology: PairRelationTopology,
        plan: DonorPlan,
    ) -> dict[str, torch.Tensor]:
        return self.predict(self.encode(graphs), rna_index, ligand_index, topology, plan)
