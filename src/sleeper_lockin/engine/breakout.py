"""Empirically-calibrated role stickiness, injury-vacuum reversion & breakout upside engine.

Grounded in 497 historical NBA injury-surge-then-return events (2025-26 & 2026-27):
- Baseline fill-in minutes retention after starter returns: 48.1% (17.4m -> 25.0m -> 21.1m)
- Factor 1 (Young runway): Age <= 22 keeps 54.7% vs Age 30+ keeps 26.7%; 8+g absence 52.9%; FPM >= 0.90 59.7%
- Factor 2 (Lineup compatibility): Pure C behind C keeps 22.5% vs diff-pos floor sharing 51.1%
- Factor 3 (2nd long-term injury): 1+ other core out keeps 52.8% vs 0 others out 40.1%
- Factor 4 (Bad/tanking team & returning vet): < .42 win% keeps 64.6% (64.0% vet 29+) vs contender >= .55 40.0%
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo
from sleeper_lockin.engine.lockin_dp import _pos_bucket_from_sleeper
from sleeper_lockin.features import DEFAULT_AGE, DEFAULT_AVAIL_RATE, _ensure_schema, compute_player_durability_stats
from sleeper_lockin.utils import calc_fpts_vec


def _resolve_info_by_key(snapshot: LeagueSnapshot) -> dict[str, PlayerInfo]:
    """Map player_key -> best PlayerInfo (preferring ACT, rostered team, and bio fields)."""
    out: dict[str, PlayerInfo] = {}
    ranks: dict[str, tuple[int, int, int]] = {}
    for info in snapshot.players_db.values():
        pk = info.player_key
        if not pk:
            continue
        rk = (
            1 if info.status == "ACT" else 0,
            1 if info.team else 0,
            1 if info.birth_date else 0,
        )
        if pk not in out or rk > ranks[pk]:
            ranks[pk] = rk
            out[pk] = info
    return out


def _player_age(info: PlayerInfo | None, ref_date: pd.Timestamp) -> float:
    if info is None:
        return DEFAULT_AGE
    if info.birth_date:
        try:
            bd = pd.Timestamp(str(info.birth_date))
            if pd.notna(bd):
                return float(np.clip((ref_date - bd).days / 365.25, 18.0, 44.0))
        except (TypeError, ValueError):
            pass
    if info.age is not None:
        return float(np.clip(float(info.age), 18.0, 44.0))
    return DEFAULT_AGE


def compute_role_stickiness_and_breakout_profiles(
    history_df: pd.DataFrame,
    snapshot: LeagueSnapshot,
    durability_map: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """Compute per-player role stickiness, ROS role multiplier, breakout score, and team IR vacuum keep ratios."""
    if len(history_df) == 0:
        return {}, {}

    hist = _ensure_schema(history_df)
    hist["fpts"] = calc_fpts_vec(hist, scoring=snapshot.scoring_settings)
    latest_season = int(hist["season"].max())
    hist_cur = hist[hist["season"] == latest_season].copy()
    if len(hist_cur) == 0:
        return {}, {}
    hist_cur = hist_cur.sort_values(["game_date", "game_id", "player_key"]).reset_index(drop=True)
    ref_date = pd.Timestamp(hist_cur["game_date"].max())

    dur_map = durability_map if durability_map is not None else compute_player_durability_stats(hist)
    info_by_key = _resolve_info_by_key(snapshot)

    # 1. Current-season team win% from boxscore score differentials
    team_pts = hist_cur.groupby(["game_id", "team", "opponent"], as_index=False)["pts"].sum()
    opp_pts = team_pts[["game_id", "team", "pts"]].rename(columns={"team": "opponent", "pts": "opp_pts"})
    tg_wl = team_pts.merge(opp_pts, on=["game_id", "opponent"], how="left")
    tg_wl["win"] = (tg_wl["pts"] > tg_wl["opp_pts"]).astype(float)
    team_win_pct: dict[str, float] = {}
    for tm, sub in tg_wl.groupby("team", sort=False):
        team_win_pct[str(tm)] = float(sub["win"].mean()) if len(sub) >= 5 else 0.50

    # Team ordered game calendars & game_id index
    team_game_ids: dict[str, list[str]] = {}
    for tm, tg in (
        hist_cur[["team", "game_id", "game_date"]]
        .drop_duplicates(subset=["team", "game_id"])
        .sort_values(["team", "game_date", "game_id"])
        .groupby("team", sort=False)
    ):
        team_game_ids[str(tm)] = [str(g) for g in tg["game_id"].tolist()]

    # 2. Per-player current-season & previous-season stats
    prev_season_rows = hist[hist["season"] < latest_season]
    prev_avg_min: dict[str, float] = {}
    if len(prev_season_rows) > 0:
        prev_max = int(prev_season_rows["season"].max())
        p_sub = prev_season_rows[prev_season_rows["season"] == prev_max]
        prev_avg_min = p_sub.groupby("player_key")["minutes"].mean().to_dict()

    cur_stats: dict[str, dict[str, Any]] = {}
    player_gids_by_team: dict[tuple[str, str], set[str]] = {}
    player_min_by_gid: dict[tuple[str, str], float] = {}
    for pk, grp in hist_cur.groupby("player_key", sort=False):
        pk_s = str(pk)
        gp_cur = int(grp["game_id"].nunique())
        mins = pd.to_numeric(grp["minutes"], errors="coerce").fillna(0.0)
        fpts = pd.to_numeric(grp["fpts"], errors="coerce").fillna(0.0)
        tail5_m = float(mins.tail(5).mean())
        tail10_m = float(mins.tail(10).mean())
        tail10_f = float(fpts.tail(10).sum())
        tail10_ms = float(mins.tail(10).sum())
        fpm_rec = float(tail10_f / max(4.0, tail10_ms)) if tail10_ms > 0 else 0.0
        tm_latest = str(grp["team"].iloc[-1])
        cur_stats[pk_s] = {
            "gp_cur": gp_cur,
            "season_min": float(mins.mean()),
            "recent_5g_min": tail5_m,
            "recent_10g_min": tail10_m,
            "fpm_recent": fpm_rec,
            "fpts_avg": float(fpts.mean()),
            "fpts_5g": float(fpts.tail(5).mean()),
            "team": tm_latest,
            "last_gid": str(grp["game_id"].iloc[-1]),
        }
        g_ids = grp["game_id"].astype(str).tolist()
        for gid_s, tm_s, mv in zip(g_ids, grp["team"].astype(str).tolist(), mins.to_numpy(dtype=float)):
            player_gids_by_team.setdefault((tm_s, pk_s), set()).add(gid_s)
            player_min_by_gid[(pk_s, gid_s)] = float(mv)

    # Index team rosters from Sleeper ACT/injured players + history
    team_players: dict[str, set[str]] = {}
    for pk, info in info_by_key.items():
        if info.team and (info.status == "ACT" or info.injury_status or pk in cur_stats):
            team_players.setdefault(info.team, set()).add(pk)

    # 3. Core Out/IR teammates and IR vacuum keep ratios per team
    core_out_by_team: dict[str, list[dict[str, Any]]] = {}
    ir_vac_keep_ratio_by_team: dict[str, float] = {}
    for tm, out_keys in snapshot.injured_out_keys_by_team.items():
        tg_list = team_game_ids.get(tm, [])
        n_tm = len(tg_list)
        gid_idx = {g: i for i, g in enumerate(tg_list)}
        out_core: list[dict[str, Any]] = []
        tot_out_m = 0.0
        ir_out_m = 0.0
        for opk in out_keys:
            oinfo = info_by_key.get(opk)
            st = cur_stats.get(opk)
            gp_o = st["gp_cur"] if st else 0
            s_min_o = st["season_min"] if st else 0.0
            p_min_o = float(prev_avg_min.get(opk, 0.0))
            is_core = (
                (gp_o >= 1 and s_min_o >= 18.0)
                or (1 <= gp_o <= 5 and s_min_o >= 20.0)
                or (gp_o == 0 and p_min_o >= 22.0)
            )
            if not is_core:
                continue
            eff_min_o = s_min_o if gp_o >= 1 else p_min_o
            if st and st["last_gid"] in gid_idx:
                missed_since = max(0, (n_tm - 1) - gid_idx[st["last_gid"]])
            else:
                missed_since = n_tm
            o_inj = oinfo.injury_status if oinfo else None
            is_lt_ir = (o_inj in {"IR", "OFS"}) or (missed_since >= 12)
            o_pos = tuple(oinfo.fantasy_positions) if oinfo else ("F",)
            o_pb = _pos_bucket_from_sleeper(o_pos)
            o_age = _player_age(oinfo, ref_date)
            out_core.append(
                {
                    "player_key": opk,
                    "player_name": oinfo.full_name if oinfo else opk.title(),
                    "avg_min": eff_min_o,
                    "pos_set": set(o_pos),
                    "pos_bucket": o_pb,
                    "age": o_age,
                    "missed_since": missed_since,
                    "is_long_term_ir": is_lt_ir,
                    "injury_status": o_inj,
                }
            )
            tot_out_m += eff_min_o
            if is_lt_ir:
                ir_out_m += eff_min_o
        core_out_by_team[tm] = out_core
        if tot_out_m > 0:
            ir_frac = ir_out_m / tot_out_m
            ir_vac_keep_ratio_by_team[tm] = float(np.clip(0.45 * ir_frac + 0.10 * (1.0 - ir_frac), 0.10, 0.50))
        else:
            ir_vac_keep_ratio_by_team[tm] = 0.10

    # Helper to know each player's core minutes across teams (including returning core)
    def _effective_core_min(pk_check: str) -> float:
        st_c = cur_stats.get(pk_check)
        if st_c and st_c["gp_cur"] >= 1:
            return float(st_c["season_min"])
        return float(prev_avg_min.get(pk_check, 0.0))

    # 4. Build per-player breakout & stickiness profiles
    profiles: dict[str, dict[str, Any]] = {}
    all_keys = set(info_by_key.keys()) | set(cur_stats.keys())
    for pk in all_keys:
        info = info_by_key.get(pk)
        st = cur_stats.get(pk)
        tm = info.team if (info and info.team) else (st["team"] if st else "")
        if not tm:
            continue

        age = _player_age(info, ref_date)
        yexp = int(info.years_exp) if (info and info.years_exp is not None) else 3
        pos_tuple = tuple(info.fantasy_positions) if info else ("F",)
        pos_set = set(pos_tuple)
        pos_pb = _pos_bucket_from_sleeper(pos_tuple)
        inj_status = info.injury_status if info else None

        dur = dur_map.get(pk) or {}
        avail_rate = float(dur.get("avail_rate", DEFAULT_AVAIL_RATE))
        ee_rate = float(dur.get("early_exit_rate", 0.025))

        gp_cur = st["gp_cur"] if st else 0
        season_min = float(st["season_min"]) if st else 0.0
        recent_5g_min = float(st["recent_5g_min"]) if st else 0.0
        fpm_recent = float(st["fpm_recent"]) if st else 0.0
        win_pct = float(team_win_pct.get(tm, 0.50))

        out_core = [c for c in core_out_by_team.get(tm, []) if c["player_key"] != pk]
        out_min_total = sum(c["avg_min"] for c in out_core)
        out_min_same_pos = sum(c["avg_min"] for c in out_core if c["pos_bucket"] == pos_pb)
        n_core_out = len(out_core)
        max_out_missed = max((c["missed_since"] for c in out_core), default=0)

        # Pick primary out core teammate (prefer same pos_bucket, then highest avg_min)
        primary_out: dict[str, Any] | None = None
        if out_core:
            primary_out = max(
                out_core,
                key=lambda c: (1 if c["pos_bucket"] == pos_pb else 0, c["avg_min"]),
            )

        # Observed vacuum surge (exact with-vs-without split when sample allows)
        obs_surge = 0.0
        runway_games = gp_cur
        if primary_out is not None and gp_cur >= 2:
            p_gids = player_gids_by_team.get((tm, pk), set())
            o_gids = player_gids_by_team.get((tm, primary_out["player_key"]), set())
            with_g = p_gids & o_gids
            without_g = p_gids - o_gids
            if len(with_g) >= 2 and len(without_g) >= 3:
                m_with = float(np.mean([player_min_by_gid[(pk, g)] for g in with_g]))
                m_without = float(np.mean([player_min_by_gid[(pk, g)] for g in without_g]))
                obs_surge = max(0.0, m_without - m_with)
                runway_games = len(without_g)
            elif out_min_same_pos >= 18.0 or out_min_total >= 30.0:
                obs_surge = max(0.0, recent_5g_min - season_min, 0.18 * out_min_same_pos)
                runway_games = min(gp_cur, max_out_missed)

        has_active_vacuum = (obs_surge >= 2.5) and (out_min_total >= 18.0) and (primary_out is not None)

        # Count other core players (>=24m avg, active or returning core) at the same pos_bucket
        tm_all = team_players.get(tm, set())
        n_other_same_pb_core = 0
        handcuff_upside = 0.0
        handcuff_target: str | None = None
        out_key_set = snapshot.injured_out_keys_by_team.get(tm, set())

        for opk in tm_all:
            if opk == pk:
                continue
            oinfo = info_by_key.get(opk)
            if not oinfo:
                continue
            o_pb = _pos_bucket_from_sleeper(oinfo.fantasy_positions)
            if o_pb != pos_pb:
                continue
            o_eff_m = _effective_core_min(opk)
            if o_eff_m >= 24.0:
                n_other_same_pb_core += 1
                # Check healthy veteran / fragile starter ahead for handcuff upside
                if opk not in out_key_set and (season_min < 27.0 or age <= 25.0):
                    o_age = _player_age(oinfo, ref_date)
                    o_av = float((dur_map.get(opk) or {}).get("avail_rate", DEFAULT_AVAIL_RATE))
                    if o_age >= 31.0 or o_av < 0.78:
                        cand_hc = 15.0 if (age <= 22.5 and fpm_recent >= 0.75) else (12.0 if age <= 24.0 else 8.0)
                        if cand_hc > handcuff_upside:
                            handcuff_upside = cand_hc
                            handcuff_target = oinfo.full_name

        # Compute retention probability (empirically grounded in the 4 factors)
        reason_parts: list[str] = []
        if primary_out is not None and has_active_vacuum:
            ret = 0.45
            # Factor 1: Young runway & efficiency
            if age <= 22.5 or (yexp <= 1 and age <= 23.5):
                ret += 0.12
                reason_parts.append(f"Age {age:.0f} runway")
            elif age <= 25.5:
                ret += 0.03
            elif age >= 30.0:
                ret -= 0.18
                reason_parts.append(f"Age {age:.0f} vet")
            if fpm_recent >= 0.85 and runway_games >= 8:
                ret += 0.08
                reason_parts.append(f"{fpm_recent:.2f} FPM/{runway_games}g")

            # Factor 2: Lineup compatibility & positional squeeze
            is_pure_c_backup = pos_set == {"C"} and ("C" in primary_out["pos_set"])
            is_pure_pg_backup = pos_set == {"PG"} and ("PG" in primary_out["pos_set"])
            if is_pure_c_backup or is_pure_pg_backup:
                ret -= 0.20
                reason_parts.append("pure backup slot")
            elif n_other_same_pb_core >= 2:
                ret -= 0.12
                reason_parts.append(f"{n_other_same_pb_core} core {pos_pb}s ahead")
            elif (len(pos_set) >= 2 and bool(pos_set & {"SF", "PF"})) or (pos_pb != primary_out["pos_bucket"]):
                ret += 0.09
                reason_parts.append("multi-pos/floor-sharing")

            # Factor 3: 2nd long-term injury keeps pie open
            other_lt = any(c["is_long_term_ir"] for c in out_core if c["player_key"] != primary_out["player_key"])
            if n_core_out >= 2 or other_lt:
                ret += 0.11
                reason_parts.append(f"{n_core_out} core out")

            # Factor 4: Bad/tanking team & returning vet vs contender squeeze
            if win_pct < 0.42:
                ret += 0.16
                reason_parts.append(f"tank/rebuild ({win_pct*100:.0f}% W)")
                if primary_out["age"] >= 29.0:
                    ret += 0.06
            elif win_pct < 0.48 and primary_out["age"] >= 29.0:
                ret += 0.06
                reason_parts.append("vet rest risk")
            elif win_pct >= 0.58:
                ret -= 0.08
                reason_parts.append(f"contender squeeze ({win_pct*100:.0f}% W)")

            retention_prob = float(np.clip(ret, 0.18, 0.88))
            effective_stickiness = retention_prob
            return_weight = 0.45 if primary_out["is_long_term_ir"] else 0.75
            reverted_min_loss = obs_surge * (1.0 - retention_prob) * return_weight
            cur_min_ref = max(18.0, recent_5g_min, season_min)
            ros_role_mult = float(np.clip(1.0 - (reverted_min_loss / cur_min_ref) * 0.65, 0.74, 1.00))
        else:
            retention_prob = 0.90
            effective_stickiness = 0.90
            if age <= 22.0 and (recent_5g_min - season_min) >= 3.0 and win_pct < 0.44:
                ros_role_mult = 1.03
                reason_parts.append(f"Age {age:.0f} surge on rebuilding team")
            else:
                ros_role_mult = 1.00

        # Breakout Score (0-100)
        youth_pts = 28.0 if age <= 21.5 else (22.0 if age <= 23.0 else (12.0 if age <= 25.5 else (-10.0 if age >= 30.0 else 0.0)))
        surge_pts = float(np.clip((recent_5g_min - season_min) * 3.0, -8.0, 22.0)) if gp_cur >= 3 else 0.0
        eff_pts = float(np.clip((fpm_recent - 0.65) * 45.0, -10.0, 20.0)) if gp_cur >= 2 else 0.0
        stick_pts = (effective_stickiness - 0.45) * 35.0
        tank_pts = 12.0 if (win_pct < 0.44 and age <= 24.0) else 0.0
        dur_pts = (avail_rate - 0.80) * 25.0
        breakout_score = int(round(float(np.clip(30.0 + youth_pts + surge_pts + eff_pts + stick_pts + tank_pts + handcuff_upside + dur_pts, 5.0, 99.0))))

        # Role Tag & Reason
        if inj_status in {"Out", "IR", "OFS"}:
            role_tag = "IR Stash"
            bp = info.injury_body_part if (info and info.injury_body_part) else "injury"
            role_reason = f"{inj_status} ({bp}) · Dur {avail_rate*100:.0f}% · Age {age:.0f}"
        elif has_active_vacuum and primary_out is not None:
            if retention_prob >= 0.56:
                role_tag = "Sticky Breakout"
            elif retention_prob < 0.42:
                role_tag = "Short-Term Rental"
            else:
                role_tag = "Watch Return"
            prefix = f"+{obs_surge:.1f}m w/o {primary_out['player_name']} ({retention_prob*100:.0f}% stick)"
            role_reason = prefix + (f" · {', '.join(reason_parts)}" if reason_parts else "")
        elif age <= 22.5 and breakout_score >= 62:
            role_tag = "Youth Upside"
            extra = [f"Age {age:.0f}"]
            if (recent_5g_min - season_min) >= 2.0:
                extra.append(f"+{recent_5g_min - season_min:.1f}m L5")
            if win_pct < 0.44:
                extra.append("rebuilding")
            if handcuff_target:
                extra.append(f"behind {handcuff_target}")
            role_reason = " · ".join(extra)
        elif avail_rate < 0.72 or inj_status in {"Doubtful", "GTD", "DTD", "Questionable"}:
            role_tag = "Fragile / Risk"
            role_reason = f"{inj_status or 'Healthy'} · Dur {avail_rate*100:.0f}% · EE {ee_rate*100:.1f}%"
        elif avail_rate >= 0.86:
            role_tag = "Durable Core"
            extra = [f"Dur {avail_rate*100:.0f}%", f"Age {age:.0f}"]
            if handcuff_target:
                extra.append(f"HC: {handcuff_target}")
            role_reason = " · ".join(extra)
        else:
            role_tag = "Rotation"
            extra = [f"Dur {avail_rate*100:.0f}%", f"Age {age:.0f}"]
            if handcuff_target:
                extra.append(f"HC: {handcuff_target}")
            role_reason = " · ".join(extra)

        profiles[pk] = {
            "player_age": round(age, 1),
            "years_exp": yexp,
            "avail_rate": round(avail_rate, 4),
            "avail_rate_pct": int(round(avail_rate * 100.0)),
            "early_exit_rate": round(ee_rate, 4),
            "team_win_pct": round(win_pct, 3),
            "observed_vacuum_surge": round(obs_surge, 1),
            "has_active_vacuum": bool(has_active_vacuum),
            "primary_out_name": primary_out["player_name"] if primary_out else None,
            "primary_out_is_ir": bool(primary_out["is_long_term_ir"]) if primary_out else False,
            "n_core_out": int(n_core_out),
            "n_other_same_pb_core": int(n_other_same_pb_core),
            "retention_prob": round(retention_prob, 3),
            "stickiness_pct": int(round(effective_stickiness * 100.0)),
            "ros_role_mult": round(ros_role_mult, 4),
            "handcuff_upside": round(handcuff_upside, 1),
            "breakout_score": breakout_score,
            "role_tag": role_tag,
            "role_reason": role_reason,
        }

    return profiles, ir_vac_keep_ratio_by_team
