"""Transformer encoder and attention building blocks for DCVRP."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Multi-head attention module."""

    def __init__(
        self,
        head_count: int,
        query_size: int,
        key_size: int | None = None,
        value_size: int | None = None,
        key_size_per_head: int | None = None,
        value_size_per_head: int | None = None,
    ):
        super().__init__()
        self.head_count = head_count
        self.query_size = query_size
        self.key_size = query_size if key_size is None else key_size
        self.value_size = self.key_size if value_size is None else value_size
        self.key_size_per_head = (
            self.key_size // self.head_count
            if key_size_per_head is None
            else key_size_per_head
        )
        self.value_size_per_head = (
            self.value_size // self.head_count
            if value_size_per_head is None
            else value_size_per_head
        )
        self._inv_sqrt_d = self.key_size_per_head ** -0.5
        self.query_project = nn.Linear(
            self.query_size, self.head_count * self.key_size_per_head, bias=False
        )
        self.key_project = nn.Linear(
            self.key_size, self.head_count * self.key_size_per_head, bias=False
        )
        self.value_project = nn.Linear(
            self.value_size, self.head_count * self.value_size_per_head, bias=False
        )
        self.recombine = nn.Linear(
            self.head_count * self.value_size_per_head, self.value_size, bias=False
        )
        self.init_parameters()

    def init_parameters(self):
        nn.init.uniform_(self.query_project.weight, -self._inv_sqrt_d, self._inv_sqrt_d)
        nn.init.uniform_(self.key_project.weight, -self._inv_sqrt_d, self._inv_sqrt_d)
        inv_sq_dv = self.value_size_per_head ** -0.5
        nn.init.uniform_(self.value_project.weight, -inv_sq_dv, inv_sq_dv)

    def forward(self, queries, keys=None, values=None, mask=None):
        *size, l_q, _ = queries.size()
        q_proj = (
            self.query_project(queries)
            .view(-1, l_q, self.head_count, self.key_size_per_head)
            .permute(0, 2, 1, 3)
        )

        key_input = queries if keys is None else keys
        value_input = queries if values is None else values
        l_kv = key_input.size(-2)
        k_proj = (
            self.key_project(key_input)
            .view(-1, l_kv, self.head_count, self.key_size_per_head)
            .permute(0, 2, 3, 1)
        )
        v_proj = (
            self.value_project(value_input)
            .view(-1, l_kv, self.head_count, self.value_size_per_head)
            .permute(0, 2, 1, 3)
        )

        weights = q_proj.matmul(k_proj) * self._inv_sqrt_d
        if mask is not None:
            if mask.numel() * self.head_count == weights.numel():
                m = mask.view(-1, 1, l_q, l_kv).expand_as(weights)
            else:
                m = mask.view(-1, 1, 1, l_kv).expand_as(weights)
            weights = weights.masked_fill(m, -float("inf"))
        weights = F.softmax(weights, dim=-1)

        att = (
            weights.matmul(v_proj)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(*size, l_q, self.head_count * self.value_size_per_head)
        )
        return self.recombine(att)


class TransformerEncoderLayer(nn.Module):
    """Transformer encoder layer with multi-head attention, feed-forward block, and BatchNorm."""

    def __init__(self, head_count: int, model_size: int, ff_size: int):
        super().__init__()
        self.mha = MultiHeadAttention(head_count, model_size)
        self.norm1 = nn.BatchNorm1d(model_size)
        self.ff1 = nn.Linear(model_size, ff_size)
        self.ff2 = nn.Linear(ff_size, model_size)
        self.norm2 = nn.BatchNorm1d(model_size)

    def _bn(self, norm: nn.BatchNorm1d, h: torch.Tensor, mask=None) -> torch.Tensor:
        out = norm(h.transpose(1, 2)).transpose(1, 2)
        if mask is not None:
            out = out.masked_fill(mask.unsqueeze(-1), 0)
        return out

    def forward(self, h_in, mask=None):
        att = self.mha(h_in, mask=mask)
        att = self._bn(self.norm1, h_in + att, mask)
        h_out = F.relu(self.ff1(att))
        h_out = self.ff2(h_out)
        h_out = self._bn(self.norm2, att + h_out, mask)
        return h_out


class TransformerEncoder(nn.Module):
    """Stack of Transformer encoder layers."""

    def __init__(self, layer_count: int, head_count: int, model_size: int, ff_size: int):
        super().__init__()
        for l in range(layer_count):
            self.add_module(
                str(l), TransformerEncoderLayer(head_count, model_size, ff_size)
            )

    def forward(self, inputs, mask=None):
        h = inputs
        for child in self.children():
            h = child(h, mask)
        return h


class VehicleSelectionNetwork(nn.Module):
    """Per-vehicle selection sub-network using fleet and customer attention."""

    def __init__(
        self,
        veh_state_size: int = 4,
        cust_feat_size: int = 5,
        model_size: int = 64,
        head_count: int = 4,
    ):
        super().__init__()
        self.model_size = model_size
        self.veh_embedding = nn.Linear(veh_state_size, model_size)
        self.cust_embedding = nn.Linear(cust_feat_size, model_size)
        self.fleet_attention = MultiHeadAttention(head_count, model_size)
        self.cust_attention = MultiHeadAttention(head_count, model_size)
        self.decision_layer1 = nn.Linear(model_size * 3, model_size)
        self.decision_layer2 = nn.Linear(model_size, 1)

    def forward(self, my_state, all_vehicles, customers, veh_mask, cust_mask):
        all_veh_emb = self.veh_embedding(all_vehicles)
        cust_emb = self.cust_embedding(customers)
        my_emb = self.veh_embedding(my_state)
        fleet_ctx = self.fleet_attention(
            my_emb, all_veh_emb, all_veh_emb, mask=veh_mask.unsqueeze(1)
        )
        cust_ctx = self.cust_attention(
            my_emb, cust_emb, cust_emb, mask=cust_mask.unsqueeze(1)
        )
        combined = torch.cat([my_emb, fleet_ctx, cust_ctx], dim=2)
        hidden = F.relu(self.decision_layer1(combined))
        score = self.decision_layer2(hidden).squeeze(2)
        return score, hidden
