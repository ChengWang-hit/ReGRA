"""Shared local encoders, masked donor-edge memory, and adaptive pKd fusion."""

from __future__ import annotations

import math

import torch
from .local import LocalModel
from torch import nn
from .utils.dataset import CachedGraphs
from .utils.relation_transfer import PairRelationTopology

from .donors import DonorPlan


def gate_from_logit(logit: torch.Tensor, margin: float) -> torch.Tensor:
    if margin == 0:
        return torch.sigmoid(logit)
    return 0.5 + (0.5 + margin) * torch.tanh(logit / (2 + 4 * margin))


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
        hidden = int(config["hidden_dim"])
        dropout = float(config["dropout"])
        self.relation_rounds = int(config.get("relation_rounds", 1))
        if self.relation_rounds not in (1, 2, 3):
            raise ValueError("Donor relation context supports one to three rounds")
        self.mask_query_relations = bool(config.get("mask_query_relations", True))
        self.donor_relation_context = bool(config.get("donor_relation_context", True))
        self.relation_label_context = bool(config.get("relation_label_context", False))
        self.relation_edge_gate = bool(config.get("relation_edge_gate", False))
        if self.relation_edge_gate and self.relation_label_context:
            raise ValueError("Select one relation-edge pKd encoding")
        if self.relation_rounds >= 2 and self.relation_label_context:
            raise ValueError("Multi-hop donor context does not support relation-label messages")
        self.donor_reliability_reference_k = float(config.get("donor_reliability_reference_k", 10))
        if self.donor_reliability_reference_k <= 1:
            raise ValueError("Donor reliability reference K must exceed one")
        self.attention_temperature = float(config.get("attention_temperature", 1.0))
        if not math.isfinite(self.attention_temperature) or self.attention_temperature <= 0:
            raise ValueError("Attention temperature must be positive and finite")
        self.prior_centered_head = bool(config.get("prior_centered_head", False))
        self.donor_attention_centered_head = bool(
            config.get("donor_attention_centered_head", False)
        )
        self.mask_learning_donor_labels = bool(config.get("mask_learning_donor_labels", False))
        if self.prior_centered_head and self.donor_attention_centered_head:
            raise ValueError("Only one learned-head center may be enabled")
        self.use_prior_fusion = bool(config.get("use_prior_fusion", True))
        self.learned_prior_reweight = bool(config.get("learned_prior_reweight", False))
        if self.mask_learning_donor_labels and (
            self.learned_prior_reweight or self.donor_attention_centered_head
        ):
            raise ValueError(
                "Learning-label masking requires an unchanged scalar prior and head center"
            )
        self.prior_residual_gate = bool(config.get("prior_residual_gate", False))
        if self.prior_residual_gate and not self.learned_prior_reweight:
            raise ValueError("Prior residual gate requires learned prior reweighting")
        self.share_prior_attention = bool(config.get("share_prior_attention", False))
        if self.share_prior_attention and not self.learned_prior_reweight:
            raise ValueError("Shared prior attention requires learned prior reweighting")
        self.ablation_variant = config.get("ablation_variant", "full")
        if self.ablation_variant not in {
            "full", "query_prior", "query_only", "learned_only",
            "no_relation_context", "fixed_donor_weights",
        }:
            raise ValueError(f"Unknown ablation variant: {self.ablation_variant}")
        self.fixed_donor_attention = self.ablation_variant == "fixed_donor_weights"
        if self.ablation_variant == "no_relation_context" and self.donor_relation_context:
            raise ValueError("No-relation ablation must disable donor_relation_context")
        if self.ablation_variant == "learned_only" and self.use_prior_fusion:
            raise ValueError("Learned-only ablation must disable prior fusion")
        self.prediction_aware_gate = bool(config.get("prediction_aware_gate", False))
        self.mode_aware_gate = bool(config.get("mode_aware_gate", False))
        self.mode_gate_bias = (
            nn.Parameter(torch.zeros(4)) if config.get("mode_gate_bias", False) else None
        )
        self.gate_extrapolation_margin = float(config.get("gate_extrapolation_margin", 0.0))
        if not 0 <= self.gate_extrapolation_margin <= 0.5:
            raise ValueError("gate_extrapolation_margin must be between 0 and 0.5")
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
            use_rinalmo_representation=bool(config.get("use_rinalmo_representation", True)),
            use_unimol2_representation=bool(config.get("use_unimol2_representation", True)),
        )
        self.register_buffer("mean_pKd", torch.tensor(float(mean_pKd)))
        self.register_buffer("std_pKd", torch.tensor(max(float(std_pKd), 1e-6)))
        if self.ablation_variant in {"query_prior", "query_only"}:
            input_dim = 2 * hidden + (5 if self.ablation_variant == "query_prior" else 0)
            self.simple_head = nn.Sequential(
                nn.Linear(input_dim, int(config["head_hidden_dim"])),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(int(config["head_hidden_dim"]), 1),
            )
            nn.init.zeros_(self.simple_head[-1].weight)
            nn.init.zeros_(self.simple_head[-1].bias)
            return
        self.rna_message = nn.Linear(hidden, hidden, bias=False)
        self.ligand_message = nn.Linear(hidden, hidden, bias=False)
        if self.relation_edge_gate:
            self.edge_gate = nn.Sequential(
                nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 1)
            )
            nn.init.zeros_(self.edge_gate[-1].weight)
            nn.init.zeros_(self.edge_gate[-1].bias)
        if self.relation_label_context:
            self.rna_label_message = nn.Linear(1, hidden, bias=False)
            self.ligand_label_message = nn.Linear(1, hidden, bias=False)
            nn.init.zeros_(self.rna_label_message.weight)
            nn.init.zeros_(self.ligand_label_message.weight)
        self.rna_relation_norm = nn.LayerNorm(hidden)
        self.ligand_relation_norm = nn.LayerNorm(hidden)
        if self.relation_rounds >= 2:
            self.rna_message_second = nn.Linear(hidden, hidden, bias=False)
            self.ligand_message_second = nn.Linear(hidden, hidden, bias=False)
            self.rna_relation_norm_second = nn.LayerNorm(hidden)
            self.ligand_relation_norm_second = nn.LayerNorm(hidden)
        if self.relation_rounds == 3:
            self.rna_message_third = nn.Linear(hidden, hidden, bias=False)
            self.ligand_message_third = nn.Linear(hidden, hidden, bias=False)
            self.rna_relation_norm_third = nn.LayerNorm(hidden)
            self.ligand_relation_norm_third = nn.LayerNorm(hidden)
        self.donor_encoder = nn.Sequential(
            nn.Linear((2 + 2 * self.relation_rounds) * hidden + 1, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        if not self.fixed_donor_attention:
            self.query_key = nn.Linear(2 * hidden, hidden)
            self.donor_key = nn.Linear(hidden, hidden)
            self.query_key_norm = (
                nn.LayerNorm(hidden)
                if config.get("normalized_attention_keys", False)
                else nn.Identity()
            )
            self.donor_key_norm = (
                nn.LayerNorm(hidden)
                if config.get("normalized_attention_keys", False)
                else nn.Identity()
            )
        self.head = nn.Sequential(
            nn.Linear(3 * hidden, int(config["head_hidden_dim"])),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(config["head_hidden_dim"]), 1),
        )
        self.gate = nn.Sequential(
            nn.Linear(
                3 * hidden + 4 + (4 if self.mode_aware_gate else 0)
                + (2 if self.prediction_aware_gate else 0),
                hidden,
            ),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.gate_rna_norm = nn.LayerNorm(hidden)
        self.gate_ligand_norm = nn.LayerNorm(hidden)
        self.gate_context_norm = nn.LayerNorm(hidden)
        if self.learned_prior_reweight:
            self.prior_weight_head = nn.Sequential(
                nn.Linear(2 * hidden + 8, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )
            nn.init.zeros_(self.prior_weight_head[-1].weight)
            nn.init.zeros_(self.prior_weight_head[-1].bias)
            if self.prior_residual_gate:
                self.prior_mix_head = nn.Linear(2 * hidden + 8, 1)
                nn.init.zeros_(self.prior_mix_head.weight)
                nn.init.constant_(self.prior_mix_head.bias, -3.0)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def encode(self, graphs: CachedGraphs) -> tuple[torch.Tensor, torch.Tensor]:
        return self.local.rna(graphs.rna_batch), self.local.molecule(graphs.ligand_batch)

    def _learning_edge_pKd(self, topology: PairRelationTopology) -> torch.Tensor:
        if topology.edge_pKd is None:
            raise ValueError("Training-bank pKd is required for donor-edge memory")
        if self.mask_learning_donor_labels:
            return self.mean_pKd.expand_as(topology.edge_pKd)
        return topology.edge_pKd

    def _donor_relation_state(
        self,
        encoded: tuple[torch.Tensor, torch.Tensor],
        topology: PairRelationTopology,
        plan: DonorPlan,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute donor endpoint increments from the selected support graph."""
        rna, ligand = encoded
        zero_rna = rna.new_zeros((1, rna.shape[-1]))
        zero_ligand = ligand.new_zeros((1, ligand.shape[-1]))
        rna_nodes = torch.cat((rna[topology.rna_content_index], zero_rna), dim=0)
        ligand_nodes = torch.cat((ligand[topology.ligand_content_index], zero_ligand), dim=0)
        rna_msg = self.rna_message(rna_nodes)
        ligand_msg = self.ligand_message(ligand_nodes)
        adj = topology.adjacency
        if self.relation_edge_gate:
            if topology.edge_pKd is None:
                raise ValueError("Relation edge gates require training-edge pKd")
            edge_y = (self._learning_edge_pKd(topology) - self.mean_pKd) / self.std_pKd
            edge_weight = 2 * torch.sigmoid(self.edge_gate(edge_y[:, None]).flatten())
            weighted_adj = torch.zeros_like(adj)
            weighted_adj.index_put_(
                (topology.edge_rna, topology.edge_ligand), edge_weight, accumulate=True
            )
        else:
            weighted_adj = adj
        rna_sum = weighted_adj @ ligand_msg
        ligand_sum = weighted_adj.T @ rna_msg
        rna_degree = adj.sum(dim=1)
        ligand_degree = adj.sum(dim=0)
        dr = topology.edge_rna[plan.edge]
        dl = topology.edge_ligand[plan.edge]
        qr, ql = plan.query_rna_node[:, None], plan.query_ligand_node[:, None]
        mode = plan.mode[:, None]
        hidden_rna = ((mode == 1) | (mode == 3)) & self.mask_query_relations
        hidden_ligand = ((mode == 2) | (mode == 3)) & self.mask_query_relations
        exact = (mode == 0) & self.mask_query_relations

        # All incident edges disappear for a cold endpoint; warm hides every
        # duplicate of the exact target pair in both neighbor sums.
        remove_from_rna = adj[dr, ql] * (hidden_ligand | (exact & (dr == qr)))
        remove_from_ligand = adj[qr, dl] * (hidden_rna | (exact & (dl == ql)))
        remove_rna_message = weighted_adj[dr, ql] * (
            hidden_ligand | (exact & (dr == qr))
        )
        remove_ligand_message = weighted_adj[qr, dl] * (
            hidden_rna | (exact & (dl == ql))
        )
        rna_count = rna_degree[dr] - remove_from_rna
        ligand_count = ligand_degree[dl] - remove_from_ligand
        rna_mean = (
            rna_sum[dr] - remove_rna_message[..., None] * ligand_msg[ql]
        ) / rna_count.clamp_min(1)[..., None]
        ligand_mean = (
            ligand_sum[dl] - remove_ligand_message[..., None] * rna_msg[qr]
        ) / ligand_count.clamp_min(1)[..., None]
        if self.relation_label_context:
            if topology.edge_pKd is None:
                raise ValueError("Relation label context requires training-edge pKd")
            edge_y = (self._learning_edge_pKd(topology) - self.mean_pKd) / self.std_pKd
            label_sum = torch.zeros_like(adj)
            label_sum.index_put_(
                (topology.edge_rna, topology.edge_ligand), edge_y, accumulate=True
            )
            remove_rna_y = label_sum[dr, ql] * (hidden_ligand | (exact & (dr == qr)))
            remove_ligand_y = label_sum[qr, dl] * (hidden_rna | (exact & (dl == ql)))
            rna_y_mean = (label_sum.sum(dim=1)[dr] - remove_rna_y) / rna_count.clamp_min(1)
            ligand_y_mean = (
                label_sum.sum(dim=0)[dl] - remove_ligand_y
            ) / ligand_count.clamp_min(1)
            rna_mean = rna_mean + self.rna_label_message(rna_y_mean[..., None])
            ligand_mean = ligand_mean + self.ligand_label_message(ligand_y_mean[..., None])
        rna_delta = self.rna_relation_norm(torch.nn.functional.gelu(rna_mean))
        ligand_delta = self.ligand_relation_norm(torch.nn.functional.gelu(ligand_mean))
        return (
            rna_delta * (rna_count > 0)[..., None],
            ligand_delta * (ligand_count > 0)[..., None],
        )

    def _multi_hop_relation_state(
        self,
        encoded: tuple[torch.Tensor, torch.Tensor],
        topology: PairRelationTopology,
        plan: DonorPlan,
    ) -> tuple[torch.Tensor, ...]:
        rna, ligand = encoded
        rna_nodes = torch.cat((rna[topology.rna_content_index], rna.new_zeros((1, rna.shape[-1]))))
        ligand_nodes = torch.cat(
            (ligand[topology.ligand_content_index], ligand.new_zeros((1, ligand.shape[-1])))
        )
        batch_size = len(plan.mode)
        adj = topology.adjacency.unsqueeze(0).expand(batch_size, -1, -1).clone()
        rows = torch.arange(batch_size, device=adj.device)
        cold_rna = (plan.mode == 1) | (plan.mode == 3)
        cold_ligand = (plan.mode == 2) | (plan.mode == 3)
        warm = plan.mode == 0
        adj[rows[cold_rna], plan.query_rna_node[cold_rna], :] = 0
        adj[rows[cold_ligand], :, plan.query_ligand_node[cold_ligand]] = 0
        adj[rows[warm], plan.query_rna_node[warm], plan.query_ligand_node[warm]] = 0
        rna_degree = adj.sum(dim=2)
        ligand_degree = adj.sum(dim=1)
        if self.relation_edge_gate:
            if topology.edge_pKd is None:
                raise ValueError("Relation edge gates require training-edge pKd")
            edge_y = (self._learning_edge_pKd(topology) - self.mean_pKd) / self.std_pKd
            edge_weight = 2 * torch.sigmoid(self.edge_gate(edge_y[:, None]).flatten())
            weighted_base = torch.zeros_like(topology.adjacency)
            weighted_base.index_put_(
                (topology.edge_rna, topology.edge_ligand), edge_weight, accumulate=True
            )
            weighted_adj = weighted_base.unsqueeze(0) * (adj > 0)
        else:
            weighted_adj = adj

        def propagate(rna_state, ligand_state, rna_message, ligand_message, rna_norm, ligand_norm):
            rna_next = torch.bmm(weighted_adj, ligand_message(ligand_state))
            ligand_next = torch.bmm(weighted_adj.transpose(1, 2), rna_message(rna_state))
            rna_delta = rna_norm(torch.nn.functional.gelu(
                rna_next / rna_degree.clamp_min(1)[..., None]
            )) * (rna_degree > 0)[..., None]
            ligand_delta = ligand_norm(torch.nn.functional.gelu(
                ligand_next / ligand_degree.clamp_min(1)[..., None]
            )) * (ligand_degree > 0)[..., None]
            return rna_delta, ligand_delta

        rna_state = rna_nodes.unsqueeze(0).expand(batch_size, -1, -1)
        ligand_state = ligand_nodes.unsqueeze(0).expand(batch_size, -1, -1)
        first_rna, first_ligand = propagate(
            rna_state, ligand_state, self.rna_message, self.ligand_message,
            self.rna_relation_norm, self.ligand_relation_norm,
        )
        second_rna, second_ligand = propagate(
            rna_state + first_rna, ligand_state + first_ligand,
            self.rna_message_second, self.ligand_message_second,
            self.rna_relation_norm_second, self.ligand_relation_norm_second,
        )
        states = [(first_rna, first_ligand), (second_rna, second_ligand)]
        if self.relation_rounds == 3:
            states.append(propagate(
                rna_state + first_rna + second_rna,
                ligand_state + first_ligand + second_ligand,
                self.rna_message_third, self.ligand_message_third,
                self.rna_relation_norm_third, self.ligand_relation_norm_third,
            ))
        donor_rna = topology.edge_rna[plan.edge]
        donor_ligand = topology.edge_ligand[plan.edge]
        donor_rows = rows[:, None]
        return tuple(
            value[donor_rows, index]
            for rna_state, ligand_state in states
            for value, index in ((rna_state, donor_rna), (ligand_state, donor_ligand))
        )

    def _multi_hop_full_graph_state(
        self,
        encoded: tuple[torch.Tensor, torch.Tensor],
        topology: PairRelationTopology,
        plan: DonorPlan,
    ) -> tuple[torch.Tensor, ...]:
        rna, ligand = encoded
        rna_nodes = torch.cat((rna[topology.rna_content_index], rna.new_zeros((1, rna.shape[-1]))))
        ligand_nodes = torch.cat(
            (ligand[topology.ligand_content_index], ligand.new_zeros((1, ligand.shape[-1])))
        )
        adj = topology.adjacency
        if self.relation_edge_gate:
            if topology.edge_pKd is None:
                raise ValueError("Relation edge gates require training-edge pKd")
            edge_y = (self._learning_edge_pKd(topology) - self.mean_pKd) / self.std_pKd
            edge_weight = 2 * torch.sigmoid(self.edge_gate(edge_y[:, None]).flatten())
            weighted_adj = torch.zeros_like(adj)
            weighted_adj.index_put_(
                (topology.edge_rna, topology.edge_ligand), edge_weight, accumulate=True
            )
        else:
            weighted_adj = adj
        rna_degree = adj.sum(dim=1)
        ligand_degree = adj.sum(dim=0)

        def propagate(rna_state, ligand_state, rna_message, ligand_message, rna_norm, ligand_norm):
            rna_next = weighted_adj @ ligand_message(ligand_state)
            ligand_next = weighted_adj.T @ rna_message(rna_state)
            rna_delta = rna_norm(torch.nn.functional.gelu(
                rna_next / rna_degree.clamp_min(1)[..., None]
            )) * (rna_degree > 0)[..., None]
            ligand_delta = ligand_norm(torch.nn.functional.gelu(
                ligand_next / ligand_degree.clamp_min(1)[..., None]
            )) * (ligand_degree > 0)[..., None]
            return rna_delta, ligand_delta

        first_rna, first_ligand = propagate(
            rna_nodes, ligand_nodes, self.rna_message, self.ligand_message,
            self.rna_relation_norm, self.ligand_relation_norm,
        )
        second_rna, second_ligand = propagate(
            rna_nodes + first_rna, ligand_nodes + first_ligand,
            self.rna_message_second, self.ligand_message_second,
            self.rna_relation_norm_second, self.ligand_relation_norm_second,
        )
        states = [(first_rna, first_ligand), (second_rna, second_ligand)]
        if self.relation_rounds == 3:
            states.append(propagate(
                rna_nodes + first_rna + second_rna,
                ligand_nodes + first_ligand + second_ligand,
                self.rna_message_third, self.ligand_message_third,
                self.rna_relation_norm_third, self.ligand_relation_norm_third,
            ))
        donor_rna = topology.edge_rna[plan.edge]
        donor_ligand = topology.edge_ligand[plan.edge]
        return tuple(
            value[index]
            for rna_state, ligand_state in states
            for value, index in ((rna_state, donor_rna), (ligand_state, donor_ligand))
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
        attention_override: str | None = None,
    ) -> dict[str, torch.Tensor]:
        if attention_override not in (None, "prior", "uniform", "zero"):
            raise ValueError(f"Unsupported attention override: {attention_override}")
        rna, ligand = encoded
        query = torch.cat((rna[rna_index], ligand[ligand_index]), dim=-1)
        if self.ablation_variant in {"query_prior", "query_only"}:
            if self.ablation_variant == "query_prior":
                head_input = torch.cat((
                    query,
                    ((plan.base - self.mean_pKd) / self.std_pKd)[:, None],
                    torch.nn.functional.one_hot(plan.mode.long(), 4).to(query.dtype),
                ), dim=-1)
                prior = plan.base
            else:
                head_input = query
                prior = torch.full_like(plan.base, float("nan"))
            prediction = self.mean_pKd + self.std_pKd * self.simple_head(head_input).flatten()
            result = {"prediction": prediction, "learned": prediction,
                      "gate": torch.ones_like(prediction), "prior": prior,
                      "prior_alpha": torch.ones_like(prediction),
                      "prior_mix": torch.zeros_like(prediction)}
            if return_attention:
                result["attention"] = torch.zeros_like(plan.weight)
            return result
        if topology.edge_pKd is None:
            raise ValueError("Training-bank pKd is required for donor-edge memory")
        dr = topology.edge_rna[plan.edge]
        dl = topology.edge_ligand[plan.edge]
        donor_rna = rna[topology.rna_content_index[dr]]
        donor_ligand = ligand[topology.ligand_content_index[dl]]
        if self.donor_relation_context:
            if self.relation_rounds >= 2:
                relation_state = (
                    self._multi_hop_relation_state(encoded, topology, plan)
                    if self.mask_query_relations
                    else self._multi_hop_full_graph_state(encoded, topology, plan)
                )
            else:
                relation_state = self._donor_relation_state(encoded, topology, plan)
        else:
            relation_state = tuple(
                torch.zeros_like(donor_rna if index % 2 == 0 else donor_ligand)
                for index in range(2 * self.relation_rounds)
            )
        donor_y = self._learning_edge_pKd(topology)[plan.edge]
        normalized_y = (donor_y - self.mean_pKd) / self.std_pKd
        valid = plan.weight > 0
        if self.learned_prior_reweight:
            count = valid.sum(dim=1).to(query.dtype)
            entropy = -(plan.weight * torch.log(plan.weight.clamp_min(1e-12))).sum(dim=1)
            prior_features = torch.cat(
                (
                    self.gate_rna_norm(rna[rna_index]),
                    self.gate_ligand_norm(ligand[ligand_index]),
                    torch.stack(
                        (
                            count / 20,
                            plan.weight.max(dim=1).values,
                            entropy / math.log(20),
                            plan.weight.square().sum(dim=1),
                        ),
                        dim=-1,
                    ),
                    torch.nn.functional.one_hot(plan.mode.long(), 4).to(query.dtype),
                ),
                dim=-1,
            )
            prior_alpha = self.prior_weight_head(prior_features).flatten().clamp(-2, 2).exp()
            prior_logits = prior_alpha[:, None] * torch.log(plan.weight.clamp_min(1e-12))
            prior_logits = prior_logits.masked_fill(~valid, -1e9)
            prior_weights = torch.softmax(prior_logits, dim=1) * valid
            prior_weights = prior_weights / prior_weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
            candidate_prior = torch.where(
                valid.any(dim=1), (prior_weights * donor_y).sum(dim=1), plan.base
            )
            if self.prior_residual_gate:
                prior_mix = torch.sigmoid(self.prior_mix_head(prior_features).flatten())
                base = plan.base + prior_mix * (candidate_prior - plan.base)
            else:
                prior_mix = torch.ones_like(candidate_prior)
                base = candidate_prior
        else:
            base = plan.base
            prior_alpha = torch.ones_like(base)
            prior_weights = plan.weight
            prior_mix = torch.zeros_like(base)
        donor = self.donor_encoder(
            torch.cat(
                (
                    donor_rna,
                    donor_ligand,
                    *relation_state,
                    normalized_y[..., None],
                ),
                dim=-1,
            )
        )
        attention_weight = prior_weights if self.share_prior_attention else plan.weight
        if self.fixed_donor_attention or attention_override == "prior":
            attention = attention_weight / attention_weight.sum(dim=1, keepdim=True).clamp_min(1e-12)
        else:
            query_key = self.query_key_norm(self.query_key(query))
            donor_key = self.donor_key_norm(self.donor_key(donor))
            attention = (donor_key * query_key[:, None, :]).sum(dim=-1) / (
                math.sqrt(donor.shape[-1]) * self.attention_temperature
            )
            attention = attention + torch.log(attention_weight.clamp_min(1e-12))
            attention = attention.masked_fill(~valid, -1e9)
            attention = torch.softmax(attention, dim=1) * valid
            attention = attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
            if attention_override == "uniform":
                attention = valid.to(attention.dtype) / valid.sum(dim=1, keepdim=True).clamp_min(1)
            elif attention_override == "zero":
                attention = torch.zeros_like(attention)
        context = (attention[..., None] * donor).sum(dim=1)
        joined = torch.cat((query, context), dim=-1)
        head_output = self.std_pKd * self.head(joined).flatten()
        if self.donor_attention_centered_head:
            head_base = torch.where(
                valid.any(dim=1), (attention * donor_y).sum(dim=1), self.mean_pKd
            )
        else:
            head_base = base if self.prior_centered_head else self.mean_pKd
        learned = head_base + head_output
        if not self.use_prior_fusion:
            result = {
                "prediction": learned, "learned": learned,
                "gate": torch.ones_like(learned), "prior": base,
                "prior_alpha": prior_alpha, "prior_mix": prior_mix,
            }
            if return_attention:
                result["attention"] = attention
            return result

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
        gate_features = [
            self.gate_rna_norm(rna[rna_index]),
            self.gate_ligand_norm(ligand[ligand_index]),
            self.gate_context_norm(context),
            reliability,
        ]
        if self.mode_aware_gate:
            gate_features.append(torch.nn.functional.one_hot(plan.mode.long(), 4).to(query.dtype))
        if self.prediction_aware_gate:
            gate_features.extend(
                (
                    ((base - self.mean_pKd) / self.std_pKd)[:, None],
                    ((learned - base) / self.std_pKd)[:, None],
                )
            )
        gate_input = torch.cat(gate_features, dim=-1)
        gate_logit = self.gate(gate_input).flatten()
        if self.mode_gate_bias is not None:
            gate_logit = gate_logit + self.mode_gate_bias[plan.mode.long()]
        learned_weight = gate_from_logit(gate_logit, self.gate_extrapolation_margin)
        prediction = learned_weight * learned + (1 - learned_weight) * base
        result = {
            "prediction": prediction, "learned": learned, "gate": learned_weight,
            "prior": base, "prior_alpha": prior_alpha, "prior_mix": prior_mix,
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
