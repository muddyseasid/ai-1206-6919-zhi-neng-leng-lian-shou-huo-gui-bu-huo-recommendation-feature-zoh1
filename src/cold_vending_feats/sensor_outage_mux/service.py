"""Three-tier probe outage fallback mux and physical/statistical OOD spike rejection."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .contracts import (
    OutagePolicyConfig,
    PeerProbeSample,
    ProbeResolutionResult,
    StoreBaselineRecord,
)

_TIER_LABELS = {
    1: "tier1_primary",
    2: "tier2_zone_peer",
    3: "tier3_store_baseline",
    0: "unavailable",
}

# Higher severity wins when temperature and humidity resolve at different tiers.
_TIER_SEVERITY = {1: 1, 2: 2, 3: 3, 0: 4}


class SensorOutageMux:
    """Arbitrates primary probe OOD rejection and Tier-1/2/3 environmental fallback."""

    def __init__(
        self,
        policy: OutagePolicyConfig,
        store_baselines: Mapping[str, StoreBaselineRecord] | None = None,
        peer_groups: Mapping[str, Sequence[PeerProbeSample]] | None = None,
    ) -> None:
        self._policy = policy
        self._store_baselines: dict[str, StoreBaselineRecord] = dict(store_baselines or {})
        self._peer_groups: dict[str, tuple[PeerProbeSample, ...]] = {
            k: tuple(v) for k, v in (peer_groups or {}).items()
        }
        self._peer_aggregate_cache: dict[str, tuple[float, float, int]] = {}
        self._invalidation_count = 0

    @classmethod
    def from_baseline_dict(
        cls,
        policy: OutagePolicyConfig,
        raw_baselines: Mapping[str, Any],
    ) -> "SensorOutageMux":
        stores: dict[str, StoreBaselineRecord] = {}
        for sid, row in (raw_baselines.get("store_baselines") or {}).items():
            stores[str(sid)] = StoreBaselineRecord(
                store_id=str(sid),
                zone_type=str(row.get("zone_type", "chilled_fresh_0_4c")),
                baseline_temp_c=float(row.get("baseline_temp_c", 2.5)),
                temp_std_c=max(0.1, float(row.get("temp_std_c", 0.75))),
                baseline_humidity_pct=float(row.get("baseline_humidity_pct", 60.0)),
                baseline_door_open_hr=float(row.get("baseline_door_open_hr", 8.0)),
                baseline_fill_ratio=float(row.get("baseline_fill_ratio", 0.6)),
            )

        peers: dict[str, list[PeerProbeSample]] = {}
        for gkey, gval in (raw_baselines.get("peer_groups") or {}).items():
            samples: list[PeerProbeSample] = []
            for p in gval.get("peers") or []:
                samples.append(
                    PeerProbeSample(
                        cabinet_id=str(p["cabinet_id"]),
                        temp_c=float(p["temp_c"]),
                        humidity_pct=float(p["humidity_pct"]),
                        fresh=bool(p.get("fresh", True)),
                    )
                )
            peers[str(gkey)] = samples
        return cls(policy=policy, store_baselines=stores, peer_groups=peers)

    @property
    def active_config_hash(self) -> str:
        return self._policy.config_hash

    @property
    def peer_cache_size(self) -> int:
        return len(self._peer_aggregate_cache)

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_for_policy(self, new_policy: OutagePolicyConfig) -> int:
        """Clear cached peer group averages and bind updated OOD bounds on schema switch."""
        cleared = len(self._peer_aggregate_cache)
        self._peer_aggregate_cache.clear()
        self._policy = new_policy
        self._invalidation_count += 1
        return cleared

    def _is_temp_valid(
        self,
        temp_c: float | None,
        zone_type: str,
        store_baseline: StoreBaselineRecord | None,
    ) -> tuple[bool, str | None]:
        if temp_c is None or not math.isfinite(temp_c):
            return False, "PRIMARY_TEMP_MISSING"
        bounds = self._policy.temp_ood_bounds_c.get(zone_type) or (-35.0, 25.0)
        if temp_c < bounds[0] or temp_c > bounds[1]:
            return False, "OOD_PROBE_SPIKE"
        if store_baseline is not None:
            z = abs(temp_c - store_baseline.baseline_temp_c) / max(store_baseline.temp_std_c, 0.25)
            if z > self._policy.probe_zscore_ood_limit:
                return False, "OOD_ZSCORE_EXCEEDED"
        return True, None

    def _is_humidity_valid(self, humidity_pct: float | None) -> tuple[bool, str | None]:
        if humidity_pct is None or not math.isfinite(humidity_pct):
            return False, "PRIMARY_HUMIDITY_MISSING"
        low, high = self._policy.humidity_ood_bounds_pct
        if humidity_pct < low or humidity_pct > high:
            return False, "OOD_HUMIDITY_SPIKE"
        return True, None

    def _tier_confidence(self, tier: int) -> float:
        return {
            1: self._policy.tier1_confidence,
            2: self._policy.tier2_confidence,
            3: self._policy.tier3_confidence,
            0: 0.0,
        }[tier]

    def _resolve_peer_group(
        self,
        cabinet_id: str,
        zone_key: str,
        cabinet_model: str,
        zone_type: str,
        store_baseline: StoreBaselineRecord | None,
    ) -> tuple[float | None, float | None, int, int, bool] | None:
        """Aggregate healthy peer readings per signal; each peer contributes what is valid."""
        group_key = f"{zone_key}::{cabinet_model}"
        cache_key = f"{self._policy.config_hash}:{group_key}:{cabinet_id}"
        cached = self._peer_aggregate_cache.get(cache_key)
        if cached is not None:
            return cached[0], cached[1], cached[2], cached[3], True

        peers = self._peer_groups.get(group_key) or ()
        valid_temps: list[float] = []
        valid_hums: list[float] = []
        for peer in peers:
            if peer.cabinet_id == cabinet_id or not peer.fresh:
                continue
            t_ok, _ = self._is_temp_valid(peer.temp_c, zone_type, store_baseline)
            h_ok, _ = self._is_humidity_valid(peer.humidity_pct)
            if t_ok:
                valid_temps.append(peer.temp_c)
            if h_ok:
                valid_hums.append(peer.humidity_pct)
        if not valid_temps and not valid_hums:
            return None
        agg = (
            round(sum(valid_temps) / len(valid_temps), 6) if valid_temps else None,
            round(sum(valid_hums) / len(valid_hums), 6) if valid_hums else None,
            len(valid_temps),
            len(valid_hums),
        )
        self._peer_aggregate_cache[cache_key] = agg
        return agg[0], agg[1], agg[2], agg[3], False

    def resolve_probe(
        self,
        cabinet_id: str,
        store_id: str,
        zone_key: str,
        cabinet_model: str,
        zone_type: str,
        primary_temp_c: float | None,
        primary_humidity_pct: float | None,
        event_epoch_sec: float,
        cutoff_epoch_sec: float,
    ) -> ProbeResolutionResult:
        """Resolve temperature and humidity independently with OOD gating and 3-tier fallback.

        Each signal walks its own primary -> zone peer -> store baseline chain, so a
        disconnected humidity probe never discards a healthy primary temperature.
        """
        store_baseline = self._store_baselines.get(store_id)
        reasons: list[str] = []
        ood_rejected = False

        age_sec = cutoff_epoch_sec - event_epoch_sec
        is_stale = age_sec > self._policy.max_probe_staleness_sec
        if is_stale:
            reasons.append("STALE_PROBE_READING")

        t_ok, t_reason = self._is_temp_valid(primary_temp_c, zone_type, store_baseline)
        h_ok, h_reason = self._is_humidity_valid(primary_humidity_pct)
        for reason in (t_reason, h_reason):
            if reason:
                reasons.append(reason)
                if reason.startswith("OOD_"):
                    ood_rejected = True

        # Fast path: both signals fresh and valid on the primary probe.
        if not is_stale and t_ok and h_ok:
            return ProbeResolutionResult(
                cabinet_id=cabinet_id,
                store_id=store_id,
                config_hash=self._policy.config_hash,
                resolved_temp_c=round(float(primary_temp_c), 6),
                resolved_humidity_pct=round(float(primary_humidity_pct), 6),
                fallback_tier=1,
                tier_label="tier1_primary",
                confidence=self._policy.tier1_confidence,
                ood_rejected=False,
                reason_codes=("PRIMARY_HEALTHY",),
                peer_sample_count=0,
                peer_cache_hit=False,
                temp_source="tier1_primary",
                humidity_source="tier1_primary",
                temp_confidence=self._policy.tier1_confidence,
                humidity_confidence=self._policy.tier1_confidence,
            )

        peer_temp_avg: float | None = None
        peer_hum_avg: float | None = None
        peer_temp_count = 0
        peer_hum_count = 0
        peer_cache_hit = False
        peer_agg = self._resolve_peer_group(
            cabinet_id=cabinet_id,
            zone_key=zone_key,
            cabinet_model=cabinet_model,
            zone_type=zone_type,
            store_baseline=store_baseline,
        )
        if peer_agg is not None:
            peer_temp_avg, peer_hum_avg, peer_temp_count, peer_hum_count, peer_cache_hit = peer_agg

        def resolve_signal(
            primary_value: float | None,
            primary_ok: bool,
            peer_avg: float | None,
            baseline_value: float | None,
        ) -> tuple[float | None, int]:
            if not is_stale and primary_ok and primary_value is not None:
                return round(float(primary_value), 6), 1
            if peer_avg is not None:
                return peer_avg, 2
            if baseline_value is not None:
                return round(float(baseline_value), 6), 3
            return None, 0

        temp_val, temp_tier = resolve_signal(
            primary_temp_c,
            t_ok,
            peer_temp_avg,
            None if store_baseline is None else store_baseline.baseline_temp_c,
        )
        hum_val, hum_tier = resolve_signal(
            primary_humidity_pct,
            h_ok,
            peer_hum_avg,
            None if store_baseline is None else store_baseline.baseline_humidity_pct,
        )

        used_tiers = {temp_tier, hum_tier}
        if 2 in used_tiers:
            reasons.append("TIER2_PEER_FALLBACK")
        if 3 in used_tiers:
            reasons.append("TIER3_STORE_BASELINE")
        fully_unavailable = temp_tier == 0 and hum_tier == 0
        if 0 in used_tiers:
            reasons.append("UNAVAILABLE_OOD_REJECT")
        if fully_unavailable:
            ood_rejected = True

        overall_tier = max(used_tiers, key=lambda t: _TIER_SEVERITY[t])
        temp_conf = self._tier_confidence(temp_tier)
        hum_conf = self._tier_confidence(hum_tier)
        peer_counts = []
        if temp_tier == 2:
            peer_counts.append(peer_temp_count)
        if hum_tier == 2:
            peer_counts.append(peer_hum_count)

        return ProbeResolutionResult(
            cabinet_id=cabinet_id,
            store_id=store_id,
            config_hash=self._policy.config_hash,
            resolved_temp_c=temp_val,
            resolved_humidity_pct=hum_val,
            fallback_tier=overall_tier,
            tier_label=_TIER_LABELS[overall_tier],
            confidence=min(temp_conf, hum_conf),
            ood_rejected=ood_rejected,
            reason_codes=tuple(dict.fromkeys(reasons)),
            peer_sample_count=max(peer_counts) if peer_counts else 0,
            peer_cache_hit=peer_cache_hit,
            temp_source=_TIER_LABELS[temp_tier],
            humidity_source=_TIER_LABELS[hum_tier],
            temp_confidence=temp_conf,
            humidity_confidence=hum_conf,
        )
