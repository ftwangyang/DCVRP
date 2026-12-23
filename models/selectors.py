"""Distributed vehicle selection network with decision aggregation (DVNDA)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical
from torch.func import functional_call, vmap

from .transformer import VehicleSelectionNetwork


class IndependentSelector(nn.Module):
    """DVNDA: independent per-vehicle selection networks with argmax aggregation."""

    def __init__(
        self,
        vehicle_count: int,
        vehicle_state_size: int = 4,
        customer_feature_size: int = 5,
        model_size: int = 64,
        head_count: int = 4,
    ):
        super().__init__()
        self.vehicle_count = vehicle_count
        self.model_size = model_size
        self.representation_size = model_size
        self.last_hidden: torch.Tensor | None = None
        self.vehicle_networks = nn.ModuleList([
            VehicleSelectionNetwork(
                vehicle_state_size, customer_feature_size, model_size, head_count
            )
            for _ in range(vehicle_count)
        ])

    def scores(
        self,
        vehicles: torch.Tensor,
        customers: torch.Tensor,
        vehicle_done: torch.Tensor,
        customer_mask: torch.Tensor,
    ) -> torch.Tensor:
        parameter_maps = [dict(net.named_parameters()) for net in self.vehicle_networks]
        stacked_parameters = {
            name: torch.stack([pm[name] for pm in parameter_maps], dim=0)
            for name in parameter_maps[0]
        }
        own_states = vehicles.transpose(0, 1).unsqueeze(2)
        template = self.vehicle_networks[0]

        if customer_mask.dim() == 3:
            per_vehicle_customer_masks = customer_mask.transpose(0, 1)
        else:
            per_vehicle_customer_masks = customer_mask.unsqueeze(0).expand(
                self.vehicle_count, -1, -1
            )

        def evaluate_one(params, own_state, own_customer_mask):
            return functional_call(
                template,
                params,
                (
                    own_state,
                    vehicles,
                    customers,
                    vehicle_done,
                    own_customer_mask,
                ),
                strict=True,
            )

        scores, hiddens = vmap(evaluate_one, in_dims=(0, 0, 0))(
            stacked_parameters, own_states, per_vehicle_customer_masks
        )
        self.last_hidden = hiddens.squeeze(2).transpose(0, 1)
        return scores.squeeze(2).transpose(0, 1)

    def select(
        self,
        vehicles: torch.Tensor,
        customers: torch.Tensor,
        vehicle_done: torch.Tensor,
        customer_mask: torch.Tensor,
        greedy: bool,
    ):
        safe_done = vehicle_done.clone()
        all_done = safe_done.all(dim=1)
        safe_done[all_done, 0] = False
        logits = self.scores(vehicles, customers, safe_done, customer_mask)
        logits = logits.masked_fill(safe_done, -torch.inf)
        if greedy:
            index = logits.argmax(dim=1)
        else:
            index = Categorical(logits=logits).sample()
        log_probability = logits.log_softmax(dim=1).gather(1, index.unsqueeze(1))
        return index.unsqueeze(1), logits, log_probability
