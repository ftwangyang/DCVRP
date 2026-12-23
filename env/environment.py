"""Time-driven synchronized DCVRP environment."""

from __future__ import annotations

import torch

from .dataset import DCVRPDataset


class DCVRPEnvironment:
    """Vectorized time-driven synchronized environment for DCVRP."""

    VEH_STATE_SIZE = 4  # [x, y, remaining_capacity, current_time]
    CUST_FEAT_SIZE = 5  # [x, y, demand, service_duration, appearance_time]

    def __init__(
        self,
        data: DCVRPDataset,
        nodes: torch.Tensor | None = None,
        pending_cost: float = 5.0,
        segment_count: int = 10,
        horizon: float = 1.0,
    ):
        self.veh_count = data.veh_count
        self.veh_capa = data.veh_capa
        self.veh_speed = data.veh_speed
        self.nodes = data.nodes if nodes is None else nodes
        self.minibatch_size, self.nodes_count, _ = self.nodes.size()
        self.pending_cost = float(pending_cost)
        self.device = self.nodes.device
        self.horizon = float(horizon)
        self.segment_count = int(segment_count)
        self.segment_duration = self.horizon / self.segment_count
        self.current_segment = 0
        self.selector = None
        self.policy_greedy = False
        self.new_customers = False

        self._event_vehicle: list[torch.Tensor] = []
        self._event_valid: list[torch.Tensor] = []
        self._event_customer: list[torch.Tensor] = []
        self._event_start: list[torch.Tensor] = []
        self._event_arrival: list[torch.Tensor] = []
        self._event_distance: list[torch.Tensor] = []
        self._event_origin: list[torch.Tensor] = []
        self._event_vehicle_state: list[torch.Tensor] = []
        self._transition_refund = self.nodes.new_zeros((self.minibatch_size, 1))
        self._finalized = False
        self.cur_row_active = torch.ones(
            (self.minibatch_size, 1), dtype=torch.bool, device=self.device
        )

    def reset(self):
        B, V = self.minibatch_size, self.veh_count
        self.vehicles = self.nodes.new_zeros((B, V, self.VEH_STATE_SIZE))
        self.vehicles[:, :, :2] = self.nodes[:, 0:1, :2]
        self.vehicles[:, :, 2] = self.veh_capa
        self.vehicles[:, :, 3] = 0.0
        self._boundary_obs_xy = self.vehicles[:, :, :2].clone()
        self._boundary_mid_edge = torch.zeros(
            (B, V), dtype=torch.bool, device=self.device
        )
        self._row_cutoff = self.nodes.new_zeros((B,))

        self.veh_done = torch.zeros((B, V), dtype=torch.bool, device=self.device)
        self.returned_to_depot = torch.zeros(
            (B, V), dtype=torch.bool, device=self.device
        )
        self.done = False
        self.served = torch.zeros(
            (B, self.nodes_count), dtype=torch.bool, device=self.device
        )
        self.current_segment = 0
        self.cust_mask = torch.ones(
            (B, self.nodes_count), dtype=torch.bool, device=self.device
        )
        self.cust_mask[:, 0] = False
        self.total_cust_mask = (
            self.cust_mask[:, None, :].expand(-1, V, -1).clone()
        )
        self._sync_visibility()
        self.new_customers = False
        self.total_distance = self.nodes.new_zeros(B)
        self.last_node = torch.zeros((B, V), dtype=torch.long, device=self.device)
        self._clear_interval_events()
        self._transition_refund = self.nodes.new_zeros((B, 1))
        self._finalized = False
        self._depart_time = self.nodes.new_full(
            (B, self.nodes_count), float("inf")
        )
        self._depart_time[:, 0] = 0.0
        self._construct_steps = 0
        self._rebuild_mask()
        self._update_cur_veh()

    def _is_final_stage(self) -> bool:
        return self.current_segment >= self.segment_count - 1

    def _visibility_cutoff_for_segment(self, segment: int) -> float:
        """Return disclosure time cutoff for the given decision interval."""
        return min(self.horizon, segment * self.segment_duration)

    def _visibility_cutoff(self) -> float:
        return self._visibility_cutoff_for_segment(self.current_segment)

    def _sync_visibility(self) -> None:
        cutoff = self._visibility_cutoff()
        self._row_cutoff.fill_(cutoff)
        reveal = (self.nodes[:, :, 4] <= self._row_cutoff[:, None] + 1e-7) & (
            ~self.served
        )
        self.cust_mask = self.cust_mask & ~reveal
        reveal_expanded = reveal[:, None, :].expand(-1, self.veh_count, -1)
        self.total_cust_mask = self.total_cust_mask & ~reveal_expanded
        self.new_customers = bool(reveal.any())

    def _advance_final_tail_causally(self) -> None:
        """Advance per-instance causal clock for tail arrivals in (T_beta, T]."""
        if not self._is_final_stage():
            return
        B, N = self.minibatch_size, self.nodes_count
        revealed_any = False
        for _ in range(N):
            has_feasible = (~self.mask[:, :, 1:]).any(dim=2).any(dim=1)
            unrev = (
                self.cust_mask[:, 1:]
                & (~self.served[:, 1:])
                & (self.nodes[:, 1:, 4] <= self.horizon + 1e-7)
            )
            need_adv = (~has_feasible) & unrev.any(dim=1)
            if not bool(need_adv.any().item()):
                break

            rel_times = torch.where(
                unrev,
                self.nodes[:, 1:, 4],
                self.nodes.new_full((B, N - 1), float("inf")),
            )
            next_t = rel_times.amin(dim=1).clamp(max=self.horizon)
            self._row_cutoff = torch.where(
                need_adv,
                torch.maximum(self._row_cutoff, next_t),
                self._row_cutoff,
            )
            self.vehicles = self.vehicles.clone()
            self.vehicles[:, :, 3] = torch.where(
                need_adv[:, None],
                torch.maximum(self.vehicles[:, :, 3], self._row_cutoff[:, None]),
                self.vehicles[:, :, 3],
            )
            reveal = (
                (self.nodes[:, :, 4] <= self._row_cutoff[:, None] + 1e-7)
                & self.cust_mask
                & (~self.served)
            )
            reveal[:, 0] = False
            if bool(reveal.any().item()):
                self.cust_mask = self.cust_mask & ~reveal
                self.total_cust_mask = (
                    self.total_cust_mask
                    & ~reveal[:, None, :].expand(-1, self.veh_count, -1)
                )
                revealed_any = True
            self._rebuild_mask()
        if revealed_any:
            self.new_customers = True

    def _planning_vehicles(self) -> torch.Tensor:
        """Vehicle states including interpolated mid-edge positions at interval boundaries."""
        if not bool(self._boundary_mid_edge.any().item()):
            return self.vehicles
        obs = self.vehicles.clone()
        obs[:, :, :2] = torch.where(
            self._boundary_mid_edge.unsqueeze(-1),
            self._boundary_obs_xy,
            obs[:, :, :2],
        )
        return obs

    def _rebuild_mask(self):
        self.mask = self.total_cust_mask | self.served[:, None, :]
        # Capacity constraint (single load per vehicle over the full horizon).
        cap_mask = (
            self.vehicles[:, :, 2].unsqueeze(-1) + 1e-7 < self.nodes[:, None, :, 2]
        )
        self.mask = self.mask | cap_mask
        self.mask = self.mask | self.veh_done[:, :, None]

        # Departure toward any customer must occur no later than the horizon.
        depart_time = self.vehicles[:, :, 3].unsqueeze(-1).expand(
            -1, -1, self.nodes_count
        )
        time_mask = depart_time > (self.horizon + 1e-6)
        time_mask[:, :, 0] = False
        self.mask = self.mask | time_mask

        # Mask depot while the vehicle still has a feasible customer.
        has_feasible_customer = (~self.mask[:, :, 1:]).any(dim=2)
        self.mask[:, :, 0] = has_feasible_customer

    def _update_mask_after_action(self, cust_idx: torch.Tensor):
        new_served = self.served.clone()
        new_served.scatter_(1, cust_idx, cust_idx > 0)
        self.served = new_served
        assigned = (cust_idx > 0).squeeze(-1)
        batch = torch.arange(self.minibatch_size, device=self.device)
        customer = cust_idx.squeeze(-1)
        depart = self._last_start[:, 0]

        self._depart_time = self._depart_time.clone()
        self._depart_time[batch, customer] = torch.where(
            assigned, depart, self._depart_time[batch, customer]
        )
        self._rebuild_mask()

    def _update_vehicles(self, dest: torch.Tensor):
        self._last_start = self.cur_veh[:, :, 3].detach().clone()
        self._last_origin = self.cur_veh[:, :, :2].detach().clone()
        wait_in_place = getattr(self, "_wait_in_place", None)
        if wait_in_place is None:
            wait_in_place = torch.zeros(
                (self.minibatch_size, 1), dtype=torch.bool, device=self.device
            )

        dist = torch.norm(
            self.cur_veh[:, 0, :2] - dest[:, 0, :2], dim=1, keepdim=True
        )
        travel_time = dist / self.veh_speed
        service_dur = dest[:, :, 3]
        arrival_time = self.cur_veh[:, :, 3] + travel_time
        service_start = torch.maximum(arrival_time, dest[:, :, 4])
        departure_time = service_start + service_dur

        new_cur_veh = self.cur_veh.clone()
        new_cur_veh[:, :, :2] = dest[:, :, :2]
        new_cur_veh[:, :, 2] = (
            new_cur_veh[:, :, 2] - dest[:, :, 2]
        ).clamp(min=0.0)
        new_cur_veh[:, :, 3] = departure_time

        dist = torch.where(wait_in_place, torch.zeros_like(dist), dist)
        arrival_time = torch.where(
            wait_in_place, self.cur_veh[:, :, 3], arrival_time
        )
        new_cur_veh = torch.where(
            wait_in_place.unsqueeze(2), self.cur_veh, new_cur_veh
        )

        updated = self.vehicles.clone()
        updated.scatter_(
            1,
            self.cur_veh_idx[:, :, None].expand(-1, -1, self.VEH_STATE_SIZE),
            new_cur_veh,
        )
        self.vehicles = updated
        self.cur_veh = new_cur_veh
        self._last_arrival = arrival_time.detach().clone()
        return dist, arrival_time

    def _update_done(self, cust_idx: torch.Tensor):
        is_depot = cust_idx == 0
        wait_in_place = getattr(self, "_wait_in_place", None)
        if wait_in_place is not None:
            curr_ret = self.returned_to_depot.gather(1, self.cur_veh_idx)
            new_ret = torch.where(wait_in_place, curr_ret, is_depot)
            self.returned_to_depot = self.returned_to_depot.clone().scatter_(
                1, self.cur_veh_idx, new_ret
            )
        else:
            self.returned_to_depot = self.returned_to_depot.clone().scatter_(
                1, self.cur_veh_idx, is_depot
            )

    def _sync_vehicle_completion(self) -> None:
        feasible_customer = (~self.mask[:, :, 1:]).any(dim=2)
        self.veh_done = self.returned_to_depot & ~feasible_customer
        if self._is_final_stage():
            self.done = bool(self.veh_done.all().item()) and not bool(
                feasible_customer.any().item()
            )

    def _update_cur_veh(self):
        if self.selector is None:
            raise RuntimeError("Selector is not configured on environment.")
        feasible_customer = (~self.mask[:, :, 1:]).any(dim=2)
        feasible_vehicle = feasible_customer & (~self.veh_done)
        row_has_feasible_vehicle = feasible_vehicle.any(dim=1)
        self.cur_row_active = row_has_feasible_vehicle.unsqueeze(1)
        effective_vehicle_done = torch.where(
            row_has_feasible_vehicle[:, None],
            self.veh_done | (~feasible_vehicle),
            self.veh_done,
        )
        # Keep depot visible to the vehicle selector alongside available customers.
        selector_cust_mask = self.mask.clone()
        selector_cust_mask[:, :, 0] = False

        index, _, log_probability = self.selector.select(
            self._planning_vehicles(),
            self.nodes,
            effective_vehicle_done,
            selector_cust_mask,
            greedy=self.policy_greedy,
        )
        self.cur_veh_idx = index
        self.cur_vehicle_logp = torch.where(
            self.cur_row_active,
            log_probability,
            torch.zeros_like(log_probability),
        )
        hidden = getattr(self.selector, "last_hidden", None)
        if hidden is None:
            hidden = self.vehicles.new_zeros(
                self.minibatch_size,
                self.veh_count,
                int(getattr(self.selector, "representation_size", 64)),
            )
        self.cur_vehicle_hidden = hidden.gather(
            1, index[:, :, None].expand(-1, -1, hidden.size(-1))
        )
        index_state = index[:, :, None].expand(-1, -1, self.VEH_STATE_SIZE)
        self.cur_veh = self.vehicles.gather(1, index_state)
        index_nodes = index[:, :, None].expand(-1, -1, self.nodes_count)
        self.cur_veh_mask = self.mask.gather(1, index_nodes)

    def _record_tensor_event(
        self,
        customer_index: torch.Tensor,
        distance: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> None:
        self._event_vehicle.append(self.cur_veh_idx.detach().clone())
        self._event_valid.append(
            torch.ones_like(customer_index, dtype=torch.bool)
            if valid is None
            else valid.detach().clone()
        )
        self._event_customer.append(customer_index.detach().clone())
        self._event_start.append(self._last_start.detach().clone())
        self._event_arrival.append(self._last_arrival.detach().clone())
        self._event_distance.append(distance.detach().clone())
        self._event_origin.append(self._last_origin.detach().clone())
        self._event_vehicle_state.append(self.cur_veh.detach().clone())

    def _latest_per_vehicle(
        self,
        vehicles: torch.Tensor,
        valid: torch.Tensor,
        values: torch.Tensor,
        empty: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather the latest valid event payload per vehicle."""
        event_count = vehicles.size(1)
        event_order = torch.arange(
            event_count, device=self.device, dtype=torch.int64
        ).view(1, event_count, 1)
        vehicle_one_hot = torch.nn.functional.one_hot(
            vehicles, num_classes=self.veh_count
        ).to(torch.bool)
        valid_event = valid.unsqueeze(-1) & vehicle_one_hot
        latest_event = torch.where(
            valid_event,
            event_order,
            event_order.new_full((1, 1, 1), -1),
        ).amax(dim=1)
        gather_index = latest_event.clamp_min(0).unsqueeze(-1).expand(
            -1, -1, values.size(-1)
        )
        latest = values.gather(1, gather_index)
        has_event = latest_event >= 0
        latest = torch.where(has_event.unsqueeze(-1), latest, empty)
        return latest, has_event

    def _execute_until_boundary(self, boundary: float) -> torch.Tensor:
        """Execute planned routes up to the interval boundary and roll back unstarted legs."""
        B, V = self.minibatch_size, self.veh_count
        T = float(boundary)

        if not self._event_start:
            self.vehicles = self._segment_vehicle_snapshot.clone()
            self.vehicles[:, :, 3] = torch.maximum(
                self.vehicles[:, :, 3], self.vehicles.new_full((B, V), T)
            )
            return self.nodes.new_zeros((B, 1))

        vehicles = torch.stack(self._event_vehicle, dim=1).squeeze(-1)
        valid = torch.stack(self._event_valid, dim=1).squeeze(-1)
        customers = torch.stack(self._event_customer, dim=1).squeeze(-1)
        starts = torch.stack(self._event_start, dim=1).squeeze(-1)
        arrivals = torch.stack(self._event_arrival, dim=1).squeeze(-1)
        distances = torch.stack(self._event_distance, dim=1).squeeze(-1)
        origins = torch.stack(self._event_origin, dim=1)
        if origins.dim() == 4:
            origins = origins.squeeze(2)
        states = torch.stack(self._event_vehicle_state, dim=1)
        if states.dim() == 4:
            states = states.squeeze(2)
        finishes = states[:, :, 3]

        # Commit legs started before intermediate boundaries (or <= horizon at termination).
        if T >= self.horizon - 1e-6:
            committed = (starts <= (T + 1e-6)) & valid
            not_started = (starts > (T + 1e-6)) & valid
        else:
            committed = (starts < (T - 1e-6)) & valid
            not_started = (starts >= (T - 1e-6)) & valid

        # Interpolate mid-edge progress at the boundary on both customer and depot edges.
        mid_edge = committed & (arrivals > (T + 1e-6))
        depot_mid_edge = mid_edge & (customers == 0)
        cust_mid_edge = mid_edge & (customers > 0)
        travel_dur = (arrivals - starts).clamp_min(1e-12)
        rho = ((T - starts) / travel_dur).clamp(0.0, 1.0)
        partial_refund = torch.where(
            depot_mid_edge, (1.0 - rho) * distances, torch.zeros_like(distances)
        )
        refund = (
            torch.where(not_started, distances, torch.zeros_like(distances)).sum(
                dim=1, keepdim=True
            )
            + partial_refund.sum(dim=1, keepdim=True)
        )

        valid_removed = not_started & (customers > 0)
        removal_counts = torch.zeros_like(self.served, dtype=torch.int32)
        removal_counts.scatter_add_(1, customers, valid_removed.to(torch.int32))
        removed = removal_counts > 0
        self.served = self.served & ~removed
        inf_t = self._depart_time.new_full(self._depart_time.shape, float("inf"))
        self._depart_time = torch.where(removed, inf_t, self._depart_time)
        self._depart_time[:, 0] = 0.0

        dest_xy = states[:, :, :2]
        interp_xy = origins + rho.unsqueeze(-1) * (dest_xy - origins)
        event_xy = torch.where(depot_mid_edge.unsqueeze(-1), interp_xy, dest_xy)
        obs_xy = torch.where(mid_edge.unsqueeze(-1), interp_xy, dest_xy)
        event_cap = states[:, :, 2]
        event_time = torch.where(
            depot_mid_edge,
            finishes.new_full(finishes.shape, T),
            torch.maximum(finishes, finishes.new_full(finishes.shape, T)),
        )
        event_payload = torch.cat(
            [event_xy, event_cap.unsqueeze(-1), event_time.unsqueeze(-1)], dim=-1
        )
        snapshot_payload = self._segment_vehicle_snapshot.clone()
        restored, has_committed = self._latest_per_vehicle(
            vehicles, committed, event_payload, snapshot_payload
        )
        obs_payload = torch.cat(
            [obs_xy, cust_mid_edge.unsqueeze(-1).to(obs_xy.dtype)], dim=-1
        )
        empty_obs = torch.cat(
            [
                self._segment_vehicle_snapshot[:, :, :2],
                obs_xy.new_zeros((B, V, 1)),
            ],
            dim=-1,
        )
        latest_obs, _ = self._latest_per_vehicle(
            vehicles, committed, obs_payload, empty_obs
        )
        self._boundary_obs_xy = latest_obs[:, :, :2].detach().clone()
        self._boundary_mid_edge = (latest_obs[:, :, 2] > 0.5) & has_committed
        restored = restored.clone()
        unused_time = torch.maximum(
            restored[:, :, 3], restored.new_full((B, V), T)
        )
        restored[:, :, 3] = torch.where(
            has_committed, restored[:, :, 3], unused_time
        )

        last_payload = customers.unsqueeze(-1).to(restored.dtype)
        empty_last = last_payload.new_zeros((B, V, 1))
        last_node, has_last = self._latest_per_vehicle(
            vehicles, committed, last_payload, empty_last
        )
        self.last_node = torch.where(
            has_last, last_node.squeeze(-1).long(), self.last_node
        )

        unused = ~has_committed
        restored[:, :, :2] = torch.where(
            unused.unsqueeze(-1),
            self._segment_vehicle_snapshot[:, :, :2],
            restored[:, :, :2],
        )
        restored[:, :, 2] = torch.where(
            unused,
            self._segment_vehicle_snapshot[:, :, 2],
            restored[:, :, 2],
        )
        self.vehicles = restored
        self.total_distance = self.total_distance - refund.squeeze(1)
        return refund

    def _clear_interval_events(self) -> None:
        self._event_vehicle.clear()
        self._event_valid.clear()
        self._event_customer.clear()
        self._event_start.clear()
        self._event_arrival.clear()
        self._event_distance.clear()
        self._event_origin.clear()
        self._event_vehicle_state.clear()
        self._segment_vehicle_snapshot = self.vehicles.detach().clone()

    def _planning_complete(self) -> bool:
        """True when this interval's planning stage has no feasible customers left."""
        return not bool((~self.mask[:, :, 1:]).any().item())

    def _check_segment_transition(self):
        if self._is_final_stage():
            return
        if not self._planning_complete():
            return
        next_seg_time = min(
            self.horizon, (self.current_segment + 1) * self.segment_duration
        )
        self._segment_transition(next_seg_time)

    def _segment_transition(self, seg_time: float):
        self._transition_refund += self._execute_until_boundary(seg_time)
        self.current_segment += 1
        old_mask = self.cust_mask.clone()
        self._sync_visibility()
        self.new_customers = bool((old_mask != self.cust_mask).any().item())
        self.done = False
        self.veh_done[:] = False
        self.returned_to_depot[:] = False
        self._rebuild_mask()
        self._advance_final_tail_causally()
        self._clear_interval_events()

    def _depot_return_distance(self) -> torch.Tensor:
        depot = self.nodes[:, 0, :2]
        return torch.norm(self.vehicles[:, :, :2] - depot[:, None, :], dim=-1)

    def _finalize_routes(self, reward: torch.Tensor) -> torch.Tensor:
        if self._finalized:
            return reward
        if self._event_start:
            reward = reward + self._execute_until_boundary(self.horizon)
        per_veh_extra = self._depot_return_distance()
        per_veh_extra = torch.where(
            per_veh_extra <= 1e-6, torch.zeros_like(per_veh_extra), per_veh_extra
        )
        per_veh_travel = per_veh_extra / self.veh_speed
        extra = per_veh_extra.sum(dim=1, keepdim=True)
        self.total_distance = self.total_distance + extra.squeeze(1)
        depot = self.nodes[:, 0, :2]
        away = per_veh_extra > 1e-6
        self.vehicles = self.vehicles.clone()
        self.vehicles[:, :, :2] = torch.where(
            away.unsqueeze(-1), depot[:, None, :], self.vehicles[:, :, :2]
        )
        self.vehicles[:, :, 3] = self.vehicles[:, :, 3] + per_veh_travel
        self.last_node = torch.where(
            away, torch.zeros_like(self.last_node), self.last_node
        )
        pending = self.unserved_count()
        self._finalized = True
        return reward - extra - self.pending_cost * pending

    def step(self, cust_idx: torch.Tensor):
        self._transition_refund.zero_()
        self._construct_steps += 1
        cust_idx = cust_idx.to(self.device)
        last_stage = self._is_final_stage()
        all_veh_done = self.veh_done.all(dim=1, keepdim=True)
        has_feasible_customer = (
            (~self.mask[:, :, 1:]).any(dim=2).any(dim=1, keepdim=True)
        )
        wait_in_place = (
            ((~has_feasible_customer) & (cust_idx == 0) & (not last_stage))
            | (all_veh_done & (cust_idx == 0))
        )
        self._wait_in_place = wait_in_place
        destination = self.nodes.gather(
            1, cust_idx[:, :, None].expand(-1, -1, self.CUST_FEAT_SIZE)
        )
        distance, _ = self._update_vehicles(destination)
        self._record_tensor_event(cust_idx, distance, valid=~wait_in_place)
        self.total_distance += distance.squeeze(1)
        self.last_node.scatter_(
            1,
            self.cur_veh_idx,
            torch.where(
                wait_in_place,
                self.last_node.gather(1, self.cur_veh_idx),
                cust_idx,
            ),
        )
        self._update_done(cust_idx)
        self._boundary_mid_edge = self._boundary_mid_edge.clone().scatter_(
            1,
            self.cur_veh_idx,
            torch.where(
                wait_in_place,
                self._boundary_mid_edge.gather(1, self.cur_veh_idx),
                torch.zeros_like(wait_in_place),
            ),
        )
        self._wait_in_place = None
        self._update_mask_after_action(cust_idx)
        self._advance_final_tail_causally()
        self._sync_vehicle_completion()
        reward = -distance

        max_steps = self.nodes_count * self.veh_count * (self.segment_count + 5)
        if self._construct_steps > max_steps and not self.done:
            self.done = True
            last_stage = True

        if self.done and last_stage:
            reward = self._finalize_routes(reward)
        else:
            self._check_segment_transition()
            reward = reward + self._transition_refund

        if not self.done:
            self._update_cur_veh()
        return reward

    def route_distance(self) -> torch.Tensor:
        """Cumulative physical distance of executed routes."""
        return self.total_distance.clone()

    def served_within_horizon(self) -> torch.Tensor:
        """Mask of customers dispatched within the planning horizon (Eq. 9)."""
        done = self.served.clone()
        done[:, 1:] = self.served[:, 1:] & (
            self._depart_time[:, 1:] <= (self.horizon + 1e-6)
        )
        return done

    def unserved_count(self) -> torch.Tensor:
        """Number of unserved customers per instance."""
        return (~self.served_within_horizon()).float().sum(-1, keepdim=True) - 1.0

    def qos(self) -> torch.Tensor:
        """Fraction of customers served within the planning horizon."""
        pending = self.unserved_count().squeeze(-1)
        return 1.0 - pending / float(self.nodes_count - 1)
