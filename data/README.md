# Data

`tern data` fills this folder (its place: `data_dir` in `configs/run.json`). Nothing here is part of the repository.

```
data/
  raw/                     downloaded DMA archives (deleted after reading unless keep_raw is set)
  ships.parquet            length and type of every ship on every day, filled across days (date, mmsi, length, ship_type)
  days/<YYYY-MM-DD>/
    tracks.parquet         cleaned tracks on a 10 s grid
    static.parquet         static data of every ship of the day
    reports.parquet        raw reports in the area + 0.2 deg (classes A and B), for replay and figures
    meta.json              day and source archive
    episodes.json          encounter episodes (pairs with collision risk, merged per own ship)
    companions.json        escort runs removed from the episodes
    encounters.parquet     encounters (merged episodes) with their status and plan
    changes.parquet        command changes of the own ship of every encounter
```

## Source

Danish Maritime Authority, AIS data (http://aisdata.ais.dk), daily archives `aisdk-YYYY-MM-DD.zip`. Study area: 56.3-57.3 N,
11.0-12.0 E (central Kattegat); days: 4 April to 31 July 2025 and 1 January to 30 September 2026 (392 days; the last fitting
day is 22 July 2026, the 70 later days are held out). The settings are in `configs/data.json`.

## Columns

`tracks.parquet` (one row per ship and 10 s step; x, y in UTM 32N, EPSG 25832)

| column | |
|---|---|
| mmsi | ship |
| seg | track segment (a new one after a gap > 120 s or below 2 kn) |
| k | time step: t = 10 k s after 00:00 UTC |
| x, y | position (m) |
| vx, vy | velocity (m/s): derivative of the positions smoothed over 60 s |
| status | navigational status (unified code, e.g. underway_engine) |
| special | Rule 18 status (fishing, restricted in ability to manoeuvre, constrained by draught, not under command, towing) |
| mismatch | derived speed or course disagrees with SOG/COG |

`static.parquet` (one row per ship): mmsi, cls (A, B), name, callsign, imo, ship_type, length, width, draught, a, b, c, d,
n_reports, static_variant_fields. Dimensions are the median of the day's values, the others the most frequent valid value.

`reports.parquet`: mmsi, t (s after 00:00 UTC), lat, lon, sog, cog, heading, status, cls (1 = A, 2 = B), conflict (two different
positions in the same second).

`episodes.json`: id, ego (own ship), targets, k_start, k_end, complete, reason (pair_not_ended, own_track_gap, target_track_gap).

`encounters.parquet`: date, enc, ego, k_start, k_end, n_episodes, episodes, targets, status (ok, or why the encounter cannot be
analysed), own_type, own_type_source, own_size_source, L_own (m), own_special, psi_plan (deg), U_plan_kn, n_setpoints,
k_w0, k_w1 (the window of the own track that was read), M, conflict, roles (the decision-relevant ships at the decision record:
the first avoidance, else the start), roles_json (COLREGs role of every ship of the scenes).

`changes.parquet` (one row per command change): date, enc, ego, i (0 = the encounter start), kind (start, avoid, free, adjust,
switch, return, post, out_of_plane; '?' = no scene could be built there), k_on (step of the manoeuvre onset), k_d (decision
step = onset - 30 s), psi_deg, U_kn (the new command), dpsi (deg), u (speed ratio) relative to the plan, dpsi_prev, u_prev (the
command before), M (decision-relevant ships), conflict (their MMSI), roles (their roles).

The definitions and every step are in the docstrings of `src/tern/data/`.
