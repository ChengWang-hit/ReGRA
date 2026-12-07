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
        gine_layers: int = 3,
        prior_projection_dim: int = 256,
        base_embedding_dim: int = 8,
        context_embedding_dim: int = 8,
        gine_mlp_expansion: float = 1.0,
    ):
        super().__init__()
        if cls_dim is None or cls_dim < 1:
            raise ValueError("RNA encoder requires a pretrained sequence embedding")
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
        self.cls_fusion = nn.Linear(hidden + cls_dim, hidden)

    def _edge_features(self, data: Batch) -> torch.Tensor:
        return (
            self.role(data.edge_role)
            + self.direction(data.edge_direction)
            + self.pair_type(data.edge_pair_type)
            + self.edge_pk(data.edge_pseudoknot)
        )

    def forward(self, data: Batch) -> torch.Tensor:
        context = self.context(data.context.clamp_min(0))
        context = context * data.context.ge(0).unsqueeze(-1)
        x = torch.cat(
            (
                self.prior_projection(data.node_embedding),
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
        pooled = self.cls_fusion(torch.cat((pooled, data.cls_embedding), dim=-1))
        return pooled


class MoleculeEncoder(nn.Module):
    def __init__(
        self,
        prior_dim: int,
        hidden: int = 128,
        dropout: float = 0.1,
        cls_dim: int | None = None,
        gine_layers: int = 2,
        gine_mlp_expansion: float = 1.0,
    ):
        super().__init__()
        if cls_dim is None or cls_dim < 1:
            raise ValueError("Molecule encoder requires a pretrained molecule embedding")
        self.prior = nn.Linear(prior_dim, hidden)
        self.atom = nn.Linear(8, hidden)
        self.node_init = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.LayerNorm(hidden))
        self.bond = nn.Linear(8, hidden)
        self.layers = nn.ModuleList(
            GINEBlock(hidden, dropout, gine_mlp_expansion) for _ in range(gine_layers)
        )
        self.pool = nn.Linear(hidden * 2, hidden)
        self.cls_fusion = nn.Linear(hidden + cls_dim, hidden)

    def _edge_features(self, data: Batch) -> torch.Tensor:
        return self.bond(data.bond_features)

    def forward(self, data: Batch) -> torch.Tensor:
        h = self.node_init(
            torch.cat((self.prior(data.atomic_reprs), self.atom(data.atom_features)), dim=-1)
        )
        edge = self._edge_features(data)
        for layer in self.layers:
            h = layer(h, data.edge_index, edge)
        pooled = self.pool(
            torch.cat((global_mean_pool(h, data.batch), global_max_pool(h, data.batch)), dim=-1)
        )
        pooled = self.cls_fusion(torch.cat((pooled, data.cls_embedding), dim=-1))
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
        rna_gine_layers: int = 3,
        molecule_gine_layers: int = 2,
        rna_prior_projection_dim: int = 256,
        rna_base_embedding_dim: int = 8,
        rna_context_embedding_dim: int = 8,
        gine_mlp_expansion: float = 1.0,
    ):
        super().__init__()
        self.rna = RNAEncoder(
            hidden=hidden,
            dropout=dropout,
            prior_dim=rna_prior_dim,
            cls_dim=rna_cls_dim,
            gine_layers=rna_gine_layers,
            prior_projection_dim=rna_prior_projection_dim,
            base_embedding_dim=rna_base_embedding_dim,
            context_embedding_dim=rna_context_embedding_dim,
            gine_mlp_expansion=gine_mlp_expansion,
        )
        self.molecule = MoleculeEncoder(
            prior_dim=prior_dim,
            hidden=hidden,
            dropout=dropout,
            cls_dim=molecule_cls_dim,
            gine_layers=molecule_gine_layers,
            gine_mlp_expansion=gine_mlp_expansion,
        )
