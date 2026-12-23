"""Attention-based policy network for DCVRP."""

from __future__ import annotations

import torch
import torch.nn as nn

from .selectors import IndependentSelector
from .transformer import MultiHeadAttention, TransformerEncoder


class AttentionLearner(nn.Module):
    """Attention-based encoder-decoder policy network for DVNDA."""

    def __init__(
        self,
        selector: IndependentSelector,
        customer_feature_size: int = 5,
        model_size: int = 128,
        layer_count: int = 3,
        head_count: int = 8,
        ff_size: int = 512,
        tanh_exploration: float = 10.0,
    ):
        super().__init__()
        self.selector = selector
        self.model_size = model_size
        self.inverse_sqrt_dimension = model_size ** -0.5
        self.tanh_exploration = tanh_exploration
        self.greedy = False
        # When None, vehicle decoding follows self.greedy.
        self.vehicle_greedy: bool | None = None
        self.vehicle_repr_size = int(getattr(selector, "representation_size", 64))

        self.depot_embedding = nn.Linear(customer_feature_size, model_size)
        self.customer_embedding = nn.Linear(customer_feature_size, model_size)
        self.project_vehicle_hidden = nn.Linear(self.vehicle_repr_size, model_size)

        self.customer_encoder = TransformerEncoder(
            layer_count, head_count, model_size, ff_size
        )

        self.decoder_attention = MultiHeadAttention(
            head_count=head_count,
            query_size=3 * model_size,
            key_size=model_size,
            value_size=model_size,
        )
        self.project_node_queries = nn.Linear(model_size, model_size, bias=False)
        self.project_node_keys = nn.Linear(model_size, model_size, bias=False)

    def _encode_customers(self, customers: torch.Tensor, mask: torch.Tensor | None = None):
        """Compute customer node embeddings via Transformer encoder."""
        embedding = torch.cat(
            [
                self.depot_embedding(customers[:, 0:1, :]),
                self.customer_embedding(customers[:, 1:, :]),
            ],
            dim=1,
        )
        if mask is not None:
            embedding = embedding.masked_fill(mask.unsqueeze(2), 0.0)
        self.encoded_customers = self.customer_encoder(embedding, mask)
        self.projected_keys = self.project_node_keys(self.encoded_customers)

    def _customer_log_probability(
        self, environment, last_visited_nodes: torch.Tensor
    ) -> torch.Tensor:
        """Compute log-probabilities over candidate customer nodes."""
        k_star = environment.cur_veh_idx

        last_node_idx = last_visited_nodes.gather(1, k_star)
        h_last = self.encoded_customers.gather(
            1, last_node_idx.unsqueeze(2).expand(-1, -1, self.model_size)
        )

        available = (~environment.cust_mask) & (~environment.served)
        available[:, 0] = False
        denom = available.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        h_G = (self.encoded_customers * available.unsqueeze(2)).sum(
            dim=1, keepdim=True
        ) / denom.unsqueeze(2)

        h_k = getattr(environment, "cur_vehicle_hidden", None)
        if h_k is None:
            h_k = h_last.new_zeros(h_last.size(0), 1, self.vehicle_repr_size)
        h_k = self.project_vehicle_hidden(h_k)

        context = torch.cat([h_G, h_last, h_k], dim=-1)
        glimpse = self.decoder_attention(
            context,
            self.encoded_customers,
            self.encoded_customers,
            mask=environment.cur_veh_mask,
        )

        q = self.project_node_queries(glimpse)
        compatibility = (
            q @ self.projected_keys.transpose(1, 2)
        ) * self.inverse_sqrt_dimension
        compatibility = self.tanh_exploration * compatibility.tanh()
        compatibility = compatibility.masked_fill(
            environment.cur_veh_mask, -torch.inf
        )
        return compatibility.log_softmax(dim=2).squeeze(1)

    def forward(self, environment):
        environment.selector = self.selector
        environment.policy_greedy = (
            self.greedy if self.vehicle_greedy is None else self.vehicle_greedy
        )
        environment.reset()
        self._encode_customers(environment.nodes, environment.cust_mask)

        actions, action_log_probabilities, rewards = [], [], []
        while not environment.done:
            if environment.new_customers:
                self._encode_customers(environment.nodes, environment.cust_mask)
                environment.new_customers = False

            customer_log_probability = self._customer_log_probability(
                environment, environment.last_node
            )
            if self.greedy:
                customer_index = customer_log_probability.argmax(
                    dim=1, keepdim=True
                )
            else:
                customer_index = customer_log_probability.exp().multinomial(1)

            customer_selected_logp = customer_log_probability.gather(
                1, customer_index
            )
            row_active = getattr(environment, "cur_row_active", None)
            if row_active is not None:
                customer_selected_logp = torch.where(
                    row_active,
                    customer_selected_logp,
                    torch.zeros_like(customer_selected_logp),
                )
            vehicle_logp = environment.cur_vehicle_logp
            if vehicle_logp is None:
                vehicle_logp = customer_selected_logp.new_zeros(
                    customer_selected_logp.shape
                )
            step_logp = customer_selected_logp + vehicle_logp

            actions.append(
                (environment.cur_veh_idx.clone(), customer_index.clone())
            )
            action_log_probabilities.append(step_logp)
            rewards.append(environment.step(customer_index))

        return actions, action_log_probabilities, rewards
