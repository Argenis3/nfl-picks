"""Tabla de props (sin porcentajes): proyeccion, mediana, prom. 12, ult. 3,
inclinacion Over/Under y ajustes que explican la proyeccion. Boton Analizar.

La inclinacion se mide contra la LINEA de la casa si la tienes (The Odds API);
si no, contra el promedio de 12 partidos, que es aproximadamente donde las casas
ponen sus lineas. Si la diferencia es menor a 3% se marca "Neutral": ahi el
modelo no tiene opinion.
"""
import numpy as np
import pandas as pd
import streamlit as st

from . import ui_text as T
from .models.props_model import MARKETS
from .predict import price_prop

ORDER = ["passing_yards", "completions", "passing_tds", "rushing_yards", "receiving_yards", "receptions",
         "rush_rec_yards", "anytime_td", "fg_made", "kicking_points"]
MKT_SHORT = {"passing_yards": "Yardas de pase", "completions": "Pases completos", "passing_tds": "TD de pase",
             "rushing_yards": "Yardas terrestres", "receiving_yards": "Yardas recepción", "receptions": "Recepciones",
             "rush_rec_yards": "Yardas tierra+rec.", "anytime_td": "TD (cualquier momento)",
             "fg_made": "Goles de campo", "kicking_points": "Puntos pateador"}

CSS = """
<style>
.pt-h{font-size:13px;color:#aab3c2;font-weight:600;padding:4px 0}
.pt-c{font-size:14px;padding:6px 0;line-height:1.25}
.pt-name{font-weight:700} .pt-name small{color:#8b95a7;font-weight:400;margin-left:4px}
.pt-proj{font-weight:700}
.pt-lean{display:inline-block;padding:2px 9px;border-radius:9px;font-size:12px;background:#1e2633}
.pt-over{color:#4ade80} .pt-under{color:#f59e0b} .pt-neutral{color:#aab3c2}
.pt-chip{display:inline-block;padding:2px 8px;margin:2px 4px 2px 0;border-radius:9px;font-size:12px;background:#1e2633}
.pt-neg{color:#f59e0b} .pt-pos{color:#4ade80} .pt-play{color:#facc15}
.pm-card{background:#0f1623;border:1px solid #2a3344;border-radius:12px;padding:10px 12px;margin:8px 0 4px 0;color:#e6e9ef}
.pm-top{display:flex;justify-content:space-between;align-items:flex-start;gap:8px}
.pm-name{font-weight:700;font-size:15px;line-height:1.2} .pm-name small{color:#8b95a7;font-weight:400;margin-left:4px}
.pm-mk{font-size:12px;color:#aab3c2;margin-top:2px}
.pm-proj{font-size:22px;font-weight:700;text-align:right;line-height:1.1}
.pm-proj small{display:block;font-size:11px;color:#8b95a7;font-weight:400}
.pm-nums{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;margin:8px 0 6px 0;text-align:center}
.pm-nums div{background:#151d2b;border-radius:8px;padding:4px 2px;font-size:14px;font-weight:600}
.pm-nums small{display:block;font-size:10px;color:#8b95a7;font-weight:400}
.pm-metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin:6px 0 10px 0;text-align:center}
.pm-metrics div{background:#151d2b;border-radius:8px;padding:6px 2px;font-size:18px;font-weight:700}
.pm-metrics small{display:block;font-size:11px;color:#8b95a7;font-weight:400}
@media (max-width:480px){.pm-metrics{grid-template-columns:repeat(2,1fr)}}
</style>
"""
WIDTHS = [2.3, 1.6, 0.9, 0.9, 0.9, 0.8, 0.8, 1.0, 3.0, 1.0]


def fmt(x, mk):
    if not np.isfinite(x):
        return "—"
    return f"{x:.2f}" if mk in ("anytime_td", "passing_tds", "fg_made") else f"{x:.1f}"


def lean(row, models, line=None):
    """Contra una linea (real o 0.5 en TD): mira si P(over) supera 53% / baja de 47%
    (internamente; no se muestra). Contra el promedio: compara la proyeccion."""
    mk = row["market"]
    if mk == "anytime_td" and line is None:
        line = 0.5
    if line is not None:
        p, push = models[mk].p_over(float(row["proj"]), float(line))
        pu = 1 - p - push
        if p > 0.53 and p > pu:
            return "Over", "pt-over", line
        if pu > 0.53:
            return "Under", "pt-under", line
        return "Neutral", "pt-neutral", line
    ref = row["prom12"]
    if not np.isfinite(ref) or ref <= 0:
        return "Neutral", "pt-neutral", ref
    diff = row["proj"] / ref - 1
    if abs(diff) < 0.03:
        return "Neutral", "pt-neutral", ref
    return ("Over", "pt-over", ref) if diff > 0 else ("Under", "pt-under", ref)


def chips(row) -> str:
    out = []
    for key, lab in [("f_bajas", "bajas"), ("f_tend", "tend."), ("f_clima", "clima")]:
        v = row.get(key, np.nan)
        if np.isfinite(v) and abs(v) >= 0.02:
            out.append(f'<span class="pt-chip {"pt-pos" if v > 0 else "pt-neg"}">{lab} {100 * v:+.0f}%</span>')
    p = row.get("p_play", 1.0)
    if np.isfinite(p) and p < 1:
        out.append(f'<span class="pt-chip pt-play">Juega {100 * p:.0f}%</span>')
    note = row.get("nota_bajas", "")
    if isinstance(note, str) and note:
        out.append(f'<span class="pt-chip pt-neutral">{note}</span>')
    return "".join(out) or '<span class="pt-neutral">—</span>'


def render_table(df: pd.DataFrame, models, pg, key: str, lines: dict | None = None, max_rows: int | None = None,
                 mobile: bool = False):
    """lines: {(player_id, market): (line, dec_over, dec_under)} si hay cuotas reales.
    mobile: una tarjeta por prop en vez de la tabla de 10 columnas (que en un
    celular se apila en una sola columna y no se puede leer)."""
    st.markdown(CSS, unsafe_allow_html=True)
    df = df.copy()
    df["_o"] = df.market.map({m: i for i, m in enumerate(ORDER)})
    df = df.sort_values(["_o", "proj"], ascending=[True, False])
    if max_rows:
        df = df.head(max_rows)
    if mobile:
        return render_cards(df, models, pg, key, lines)
    heads = ["Jugador", "Mercado", "Proyección", "Mediana", "Prom. 12", "Últ. 3",
             "Línea" if lines else "Ref.", "Inclinación", "Ajustes", ""]
    for c, h in zip(st.columns(WIDTHS), heads):
        c.markdown(f'<div class="pt-h">{h}</div>', unsafe_allow_html=True)
    for i, row in enumerate(df.to_dict("records")):
        mk = row["market"]
        ln = (lines or {}).get((row["player_id"], mk))
        side, cls, ref = lean(row, models, ln[0] if ln else None)
        cells = [
            f'<span class="pt-name">{row["player_display_name"]}<small>{row["team"]} {row["position"]}</small></span>',
            MKT_SHORT[mk], f'<span class="pt-proj">{fmt(row["proj"], mk)}</span>', fmt(row["p50"], mk),
            fmt(row["prom12"], mk), fmt(row["ult3"], mk),
            (f"{ln[0]:g}" if ln else (fmt(ref, mk) if ref is not None and np.isfinite(ref) else "—")),
            f'<span class="pt-lean {cls}">{side}</span>', chips(row)]
        cols = st.columns(WIDTHS)
        for c, v in zip(cols, cells):
            c.markdown(f'<div class="pt-c">{v}</div>', unsafe_allow_html=True)
        if cols[-1].button("Analizar", key=f"{key}-{row['player_id']}-{mk}"):
            analyze(row, models, pg, ln)
    st.caption("Ref. = promedio de 12 partidos (donde suelen estar las líneas). Con tu clave de The Odds API la "
               "inclinación se calcula contra la línea real. Neutral = menos de 3% de diferencia. "
               "tend. = forma reciente frente al promedio; bajas = volumen extra o menor por compañeros fuera.")


def card_html(row, mk, side, cls, ref_txt, ref_lab) -> str:
    """Tarjeta de un prop para pantallas angostas: nombre y proyeccion arriba,
    los cuatro numeros de referencia en una rejilla y los ajustes como chips."""
    nums = "".join(f"<div>{v}<small>{lab}</small></div>" for v, lab in [
        (fmt(row["p50"], mk), "Mediana"), (fmt(row["prom12"], mk), "Prom. 12"),
        (fmt(row["ult3"], mk), "Últ. 3"), (ref_txt, ref_lab)])
    return (f'<div class="pm-card"><div class="pm-top"><div>'
            f'<div class="pm-name">{row["player_display_name"]}<small>{row["team"]} {row["position"]}</small></div>'
            f'<div class="pm-mk">{MKT_SHORT[mk]} · <span class="pt-lean {cls}">{side}</span></div></div>'
            f'<div class="pm-proj">{fmt(row["proj"], mk)}<small>proyección</small></div></div>'
            f'<div class="pm-nums">{nums}</div><div>{chips(row)}</div></div>')


def render_cards(df: pd.DataFrame, models, pg, key: str, lines: dict | None = None):
    if df.empty:
        st.info("No hay props para mostrar con estos filtros.")
        return
    for row in df.to_dict("records"):
        mk = row["market"]
        ln = (lines or {}).get((row["player_id"], mk))
        side, cls, ref = lean(row, models, ln[0] if ln else None)
        ref_txt = f"{ln[0]:g}" if ln else (fmt(ref, mk) if ref is not None and np.isfinite(ref) else "—")
        st.markdown(card_html(row, mk, side, cls, ref_txt, "Línea" if ln else "Ref."), unsafe_allow_html=True)
        if st.button("Analizar", key=f"{key}-{row['player_id']}-{mk}", width="stretch"):
            analyze(row, models, pg, ln)
    st.caption("Ref. = promedio de 12 partidos (donde suelen estar las líneas). Con tu clave de The Odds API la "
               "inclinación se calcula contra la línea real. Neutral = menos de 3% de diferencia.")


@st.dialog("Análisis del prop", width="large")
def analyze(row, models, pg, ln=None):
    mk, col = row["market"], MARKETS[row["market"]][0]
    st.markdown(f"### {row['player_display_name']} · {MKT_SHORT[mk]}")
    st.caption(f"{row['team']} vs {row['opponent_team']}")
    # Rejilla HTML en vez de st.columns: en el celular las columnas de Streamlit se
    # apilan una debajo de otra; la rejilla pasa a 2x2 y sigue entrando en pantalla.
    st.markdown(CSS + '<div class="pm-metrics">' + "".join(
        f"<div>{fmt(row[k], mk)}<small>{lab}</small></div>"
        for k, lab in [("proj", "Proyección"), ("p50", "Mediana"), ("prom12", "Prom. 12"), ("ult3", "Últ. 3")])
        + "</div>", unsafe_allow_html=True)
    st.markdown(f"**Rango probable:** la mitad de las veces entre {fmt(row['p25'], mk)} y {fmt(row['p75'], mk)}; "
                f"en 8 de cada 10 partidos entre {fmt(row['p10'], mk)} y {fmt(row['p90'], mk)}.")
    st.markdown("**De dónde sale la proyección**")
    parts = [f"Promedio de 12 partidos: {fmt(row['prom12'], mk)}"]
    for k, lab in [("f_tend", "Forma reciente (pesa más lo último, ajustado a su posición)"),
                   ("f_bajas", "Compañeros fuera / cambio de QB"), ("f_clima", "Clima del partido")]:
        v = row.get(k, np.nan)
        if np.isfinite(v) and abs(v) >= 0.005:
            parts.append(f"{lab}: {100 * v:+.0f}%")
    parts.append("El resto es el rival (lo que permite a su posición) y los puntos que se espera que anote su equipo.")
    st.markdown("\n".join(f"- {p}" for p in parts))
    if row.get("report_status"):
        st.warning(f"Disponibilidad: {row['report_status']} (juega ~{100 * row.get('p_play', 1):.0f}%)")
    h = pg[pg.player_id == row["player_id"]].sort_values("kickoff_utc").tail(8)
    if len(h) and col in h:
        st.markdown("**Últimos partidos**")
        st.dataframe(h[["season", "week", "opponent_team", col]].rename(
            columns={"season": "Temp.", "week": "Sem.", "opponent_team": "Rival", col: MKT_SHORT[mk]}),
            hide_index=True, width="stretch")
    st.markdown("**Evaluar una línea**")
    c1, c2, c3 = st.columns(3)
    default = ln[0] if ln else (0.5 if mk == "anytime_td" else float(np.floor(row["prom12"] if np.isfinite(row["prom12"]) else row["proj"]) + 0.5))
    line = c1.number_input("Línea", value=float(default), step=0.5, key="an-line")
    dov = c2.number_input("Cuota over", value=float(ln[1]) if ln and ln[1] else 1.91, step=0.01, key="an-o")
    dun = c3.number_input("Cuota under", value=float(ln[2]) if ln and ln[2] else 1.91, step=0.01, key="an-u")
    res = price_prop(models, mk, float(row["proj"]), line, dov, dun)
    best = "Over" if res["ev_over"] >= res["ev_under"] else "Under"
    ev = max(res["ev_over"], res["ev_under"])
    if ev >= 0.02:
        st.success(f"**{best} {line:g}** · EV {100 * ev:+.1f}% · cuota justa {res['fair_over' if best == 'Over' else 'fair_under']:.2f}")
    else:
        st.info(f"Sin ventaja a estas cuotas. Cuota justa: over {res['fair_over']:.2f} / under {res['fair_under']:.2f}")
