"""Quien juega esta semana y con que probabilidad.

Combina tres fuentes, de la mas fuerte a la mas debil:
  1. Roster semanal de nflverse: RES (IR/reserva), CUT, RET, DEV (practice
     squad)... -> no juega. Asi desaparece un jugador cortado como Rodgers.
  2. Reporte de lesiones: Out -> no juega; Doubtful -> 25%; Questionable -> 75%.
     Si el reporte de la semana objetivo aun no sale (se publica mie-vie), se usa el
     de la semana pasada: quien estaba Out/Doubtful y no ha vuelto a jugar se marca
     como baja probable (20%). Asi un QB con fractura (Maye) no aparece un martes.
  3. Actividad: si no aparecio en ninguno de los 2 ultimos partidos de su equipo y
     ningun reporte lo habilita, se asume que no juega (banca, suspension, etc.).

Las probabilidades 75/25 son aproximadas a la tasa historica con que juegan los
"Questionable" (~75-80%) y "Doubtful" (~20-25%).
"""
import numpy as np
import pandas as pd

P_STATUS = {"Out": 0.0, "Doubtful": 0.25, "Questionable": 0.75}
ROSTER_OUT = {"RES": "en reserva/IR", "CUT": "cortado", "RET": "retirado", "DEV": "practice squad",
              "EXE": "exento", "TRD": "traspasado", "TRC": "traspasado", "TRT": "traspasado", "SUS": "suspendido"}
HIDE_BELOW = 0.35


def availability(cands: pd.DataFrame, hist: pd.DataFrame, season: int, week: int,
                 injuries: pd.DataFrame | None, rosters: pd.DataFrame | None) -> pd.DataFrame:
    """cands: player_id, team (ultimo equipo en stats). Devuelve team corregido,
    p_play y motivo por jugador."""
    out = cands[["player_id", "team"]].drop_duplicates("player_id").copy()
    out["p_play"], out["motivo"] = 1.0, ""

    # 1) roster
    if rosters is not None and len(rosters):
        r = rosters[(rosters.season == season) & (rosters.week <= week)].sort_values("week")
        r = r.groupby("gsis_id").tail(1).set_index("gsis_id")
        st = out.player_id.map(r.status)
        rt = out.player_id.map(r.team)
        out["team"] = np.where(rt.notna() & st.isin(["ACT", "INA"]), rt, out.team)
        bad = st.isin(list(ROSTER_OUT))
        out.loc[bad, "p_play"] = 0.0
        out.loc[bad, "motivo"] = st[bad].map(ROSTER_OUT)

    # 2) lesiones
    if injuries is not None and len(injuries):
        inj = injuries[injuries.season == season]
        cur = inj[inj.week == week].drop_duplicates("gsis_id", keep="last").set_index("gsis_id")
        prev = inj[inj.week < week].sort_values("week").drop_duplicates("gsis_id", keep="last").set_index("gsis_id")
        teams_reported = set(inj[inj.week == week].team)
        for i, row in out.iterrows():
            if row.p_play == 0:
                continue
            pid = row.player_id
            if pid in cur.index:
                s = cur.at[pid, "report_status"]
                if s in P_STATUS:
                    out.at[i, "p_play"] = P_STATUS[s]
                    out.at[i, "motivo"] = {"Out": "Out", "Doubtful": "dudoso", "Questionable": "en duda"}[s]
                out.at[i, "reportado"] = True
            elif row.team not in teams_reported and pid in prev.index:
                s, wk = prev.at[pid, "report_status"], prev.at[pid, "week"]
                played_after = ((hist.player_id == pid) & (hist.season == season) & (hist.week > wk)).any()
                if s in ("Out", "Doubtful") and not played_after:
                    out.at[i, "p_play"] = 0.2
                    out.at[i, "motivo"] = f"{s} en semana {wk}; sin reporte nuevo"

    # 3) actividad: aparecio en alguno de los 2 ultimos partidos de su equipo?
    h = hist[hist.season >= season - 1]
    last_games = (h.drop_duplicates(["team", "game_id"]).sort_values("kickoff_utc")
                  .groupby("team").tail(2).groupby("team").game_id.apply(set))
    played = h.groupby("player_id").game_id.apply(set)
    reported = out.get("reportado", pd.Series(False, index=out.index)).fillna(False).astype(bool)
    for i, row in out.iterrows():
        if row.p_play == 0 or reported.at[i]:
            continue
        lg = last_games.get(row.team, set())
        if lg and not (played.get(row.player_id, set()) & lg):
            out.at[i, "p_play"] = 0.0
            out.at[i, "motivo"] = out.at[i, "motivo"] or "no jugó los 2 últimos partidos"
    return out.drop(columns=["reportado"], errors="ignore")
