from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool


def _sinusoidal(position: torch.Tensor, dimension: int = 16) -> torch.Tensor:
    scale = torch.exp(
        torch.arange(0, dimension, 2, device=position.device, dtype=torch.float32)
        * (-np.log(10000.0) / dimension)
    )
    angles = position.float().unsqueeze(-1) * scale
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)


class GINEBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float, mlp_expansion: float = 1.0):
        super().__init__()
        mlp_hidden = max(1, round(hidden * mlp_expansion))
        self.conv = GINEConv(
            nn.Sequential(nn.Linear(hidden, mlp_hidden), nn.GELU(), nn.Linear(mlp_hidden, hidden)),
            edge_dim=hidden,
            train_eps=True,
        )
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        return self.norm(
            h + self.dropout(torch.nn.functional.gelu(self.conv(h, edge_index, edge_attr)))
        )


class RNAEncoder(nn.Module):
    def __init__(
        self,
        hidden: int = 128,
        dropout: float = 0.1,
        prior_dim: int = 256,
        cls_dim: int | None = None,
        edge_mode: str = "full",
        gine_layers: int = 3,
        prior_projection_dim: int = 256,
        base_embedding_dim: int = 8,
        context_embedding_dim: int = 8,
        gine_mlp_expansion: float = 1.0,
        use_pretrained_representation: bool = True,
    ):
        super().__init__()
        if edge_mode not in {"full", "minimal", "zero"}:
            raise ValueError(f"Unsupported RNA edge mode: {edge_mode}")
        self.edge_mode = edge_mode
        self.use_pretrained_representation = use_pretrained_representation
        self.prior_projection = (
            nn.Identity()
            if prior_dim == prior_projection_dim
            else nn.Linear(prior_dim, prior_projection_dim)
        )
        self.base = nn.Embedding(5, base_embedding_dim)
        self.context = nn.Embedding(7, context_embedding_dim)
        self.node_init = nn.Sequential(
            nn.Linear(
                prior_projection_dim + base_embedding_dim + context_embedding_dim + 16 + 2,
                hidden,
            ),
            nn.LayerNorm(hidden),
        )
        self.role = nn.Embedding(4, hidden)
        self.direction = nn.Embedding(3, hidden)
        self.pair_type = nn.Embedding(8, hidden)
        self.edge_pk = nn.Embedding(2, hidden)
        self.layers = nn.ModuleList(
            GINEBlock(hidden, dropout, gine_mlp_expansion) for _ in range(gine_layers)
        )
        self.pool = nn.Linear(hidden * 2, hidden)
        self.cls_fusion = nn.Linear(hidden + cls_dim, hidden) if cls_dim else None

    def _edge_features(self, data: Batch) -> torch.Tensor:
        if self.edge_mode == "zero":
            return self.role.weight.new_zeros((data.edge_role.numel(), self.role.embedding_dim))
        if self.edge_mode == "minimal":
            return self.role(data.edge_role.eq(3).long() * 3)
        return (
            self.role(data.edge_role)
            + self.direction(data.edge_direction)
            + self.pair_type(data.edge_pair_type)
            + self.edge_pk(data.edge_pseudoknot)
        )

    def forward(self, data: Batch) -> torch.Tensor:
        context = self.context(data.context.clamp_min(0))
        context = context * data.context.ge(0).unsqueeze(-1)
        node_embedding = (
            data.node_embedding if self.use_pretrained_representation
            else torch.zeros_like(data.node_embedding)
        )
        x = torch.cat(
            (
                self.prior_projection(node_embedding),
                self.base(data.base),
                context,
                _sinusoidal(data.position),
                data.position_fraction[:, None],
                data.pseudoknot[:, None],
            ),
            dim=-1,
        )
        h = self.node_init(x)
        edge = self._edge_features(data)
        for layer in self.layers:
            h = layer(h, data.edge_index, edge)
        pooled = self.pool(
            torch.cat((global_mean_pool(h, data.batch), global_max_pool(h, data.batch)), dim=-1)
        )
        if self.cls_fusion is not None:
            cls_embedding = (
                data.cls_embedding if self.use_pretrained_representation
                else torch.zeros_like(data.cls_embedding)
            )
            pooled = self.cls_fusion(torch.cat((pooled, cls_embedding), dim=-1))
        return pooled


class MoleculeEncoder(nn.Module):
    def __init__(
        self,
        prior_dim: int,
        hidden: int = 128,
        dropout: float = 0.1,
        cls_dim: int | None = None,
        edge_mode: str = "full",
        gine_layers: int = 2,
        gine_mlp_expansion: float = 1.0,
        use_pretrained_representation: bool = True,
    ):
        super().__init__()
        if edge_mode not in {"full", "zero"}:
            raise ValueError(f"Unsupported molecule edge mode: {edge_mode}")
        self.edge_mode = edge_mode
        self.use_pretrained_representation = use_pretrained_representation
        self.prior = nn.Linear(prior_dim, hidden)
        self.atom = nn.Linear(8, hidden)
        self.node_init = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.LayerNorm(hidden))
        self.bond = nn.Linear(8, hidden)
        self.layers = nn.ModuleList(
            GINEBlock(hidden, dropout, gine_mlp_expansion) for _ in range(gine_layers)
        )
        self.pool = nn.Linear(hidden * 2, hidden)
        self.cls_fusion = nn.Linear(hidden + cls_dim, hidden) if cls_dim else None

    def _edge_features(self, data: Batch) -> torch.Tensor:
        if self.edge_mode == "zero":
            return self.bond.weight.new_zeros((data.bond_features.shape[0], self.bond.out_features))
        return self.bond(data.bond_features)

    def forward(self, data: Batch) -> torch.Tensor:
        atomic_reprs = (
            data.atomic_reprs if self.use_pretrained_representation
            else torch.zeros_like(data.atomic_reprs)
        )
        h = self.node_init(
            torch.cat((self.prior(atomic_reprs), self.atom(data.atom_features)), dim=-1)
        )
        edge = self._edge_features(data)
        for layer in self.layers:
            h = layer(h, data.edge_index, edge)
        pooled = self.pool(
            torch.cat((global_mean_pool(h, data.batch), global_max_pool(h, data.batch)), dim=-1)
        )
        if self.cls_fusion is not None:
            cls_embedding = (
                data.cls_embedding if self.use_pretrained_representation
                else torch.zeros_like(data.cls_embedding)
            )
            pooled = self.cls_fusion(torch.cat((pooled, cls_embedding), dim=-1))
        return pooled


class LocalModel(nn.Module):
    def __init__(
        self,
        prior_dim: int,
        hidden: int = 128,
        dropout: float = 0.1,
        rna_prior_dim: int = 256,
        rna_cls_dim: int | None = None,
        molecule_cls_dim: int | None = None,
        rna_edge_mode: str = "full",
        molecule_edge_mode: str = "full",
        rna_gine_layers: int = 3,
        molecule_gine_layers: int = 2,
        rna_prior_projection_dim: int = 256,
        rna_base_embedding_dim: int = 8,
        rna_context_embedding_dim: int = 8,
        gine_mlp_expansion: float = 1.0,
        use_rinalmo_representation: bool = True,
        use_unimol2_representation: bool = True,
    ):
        super().__init__()
        self.rna = RNAEncoder(
            hidden=hidden,
            dropout=dropout,
            prior_dim=rna_prior_dim,
            cls_dim=rna_cls_dim,
            edge_mode=rna_edge_mode,
            gine_layers=rna_gine_layers,
            prior_projection_dim=rna_prior_projection_dim,
            base_embedding_dim=rna_base_embedding_dim,
            context_embedding_dim=rna_context_embedding_dim,
            gine_mlp_expansion=gine_mlp_expansion,
            use_pretrained_representation=use_rinalmo_representation,
        )
        self.molecule = MoleculeEncoder(
            prior_dim=prior_dim,
            hidden=hidden,
            dropout=dropout,
            cls_dim=molecule_cls_dim,
            edge_mode=molecule_edge_mode,
            gine_layers=molecule_gine_layers,
            gine_mlp_expansion=gine_mlp_expansion,
            use_pretrained_representation=use_unimol2_representation,
        )
