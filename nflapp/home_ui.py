"""Piezas visuales de Inicio, detalle del partido e Historial.

Son funciones que devuelven HTML; app.py decide donde va cada una. Lo que se puede
tocar (tarjetas de partido y niveles del historial) es un contenedor con el HTML y un
boton transparente encima: asi la navegacion es un rerun normal de Streamlit y no se
pierde la sesion, que es lo que pasaria con un enlace <a>.
"""
import numpy as np
import pandas as pd

from . import ui_text as T
from .history import LEVELS, LEVEL_RANGE, level
from .props_ui import MKT_SHORT, fmt
from .teams import color, logo, nick

MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]

CSS = """
<style>
:root{--card:#1b1d21;--card2:#23262b;--line:#30343b;--ink:#f2f3f5;--mut:#a3a9b3;--ok:#4cc38a;--no:#f0716a}
.block-container{max-width:1280px;padding:1.2rem 1.6rem 4rem}
[data-testid="stHeader"]{background:transparent;height:0}
.lg{width:44px;height:44px;border-radius:10px;display:block;object-fit:cover}
.sm{width:32px;height:32px;border-radius:8px;display:block;object-fit:cover;flex:none}
.brand{font-size:22px;font-weight:800;letter-spacing:-.02em;color:var(--ink);white-space:nowrap}
.h{font-size:20px;font-weight:700;color:var(--ink);margin:14px 0 2px;letter-spacing:-.01em}
.h span{color:var(--mut);font-weight:500;margin-left:6px}
.note{font-size:13px;color:var(--mut);line-height:1.45}
/* Streamlit resta 1rem debajo de cada markdown: con tarjetas eso las encima */
[data-testid="stMarkdownContainer"]:has(>.box,>.mu,>.rec,>.pk-card,>.brand){margin-bottom:0}
.st-key-cfg{margin-left:auto;width:auto!important}
.st-key-hf{display:grid!important;grid-template-columns:repeat(4,1fr);gap:12px}.st-key-hf>div{width:100%!important;min-width:0}
/* navegacion */
[class*="st-key-nav-"] button{border:0;background:transparent;color:var(--mut);font-weight:600;padding:.35rem .7rem}
[class*="st-key-nav-"] button:hover{color:var(--ink);background:var(--card)}
[class*="st-key-nav-on-"] button{color:var(--ink);background:var(--card2)}
/* capa tactil: el boton invisible cubre toda la tarjeta */
[class*="st-key-tap-"]{position:relative;gap:0;height:100%}
[class*="st-key-tap-"]>div:has(.stButton){position:absolute!important;inset:0;width:100%!important;height:100%;z-index:2}
[class*="st-key-tap-"] .stButton,[class*="st-key-tap-"] .stButton>*,[class*="st-key-tap-"] button{width:100%;height:100%}
[class*="st-key-tap-"] button{opacity:0}
[class*="st-key-tap-"]:hover .tap{border-color:#59606b}
[class*="st-key-tap-"]:has(button:focus-visible) .tap{outline:2px solid #fff;outline-offset:2px}
.st-key-matchups{display:grid!important;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px}
.st-key-levels{display:grid!important;grid-template-columns:repeat(3,1fr);gap:12px}
[class*="st-key-tap-lv"]>div:first-child,[class*="st-key-tap-lv"]>div:first-child :is(div:has(.rec)){height:100%}
.st-key-matchups>div,.st-key-levels>div{width:100%!important;min-width:0}
/* tarjeta de partido */
.mu{border:1px solid var(--line);border-radius:12px;padding:16px 14px 12px;color:var(--ink);
 background:linear-gradient(100deg,color-mix(in srgb,var(--a) 20%,var(--card)),var(--card) 45%,var(--card) 55%,color-mix(in srgb,var(--h) 20%,var(--card)))}
.mu-t{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;text-align:center}
.mu-t>div:first-child,.mu-t>div:last-child{display:flex;flex-direction:column;align-items:center;gap:8px;font-weight:700;font-size:15px}
.mu-w{font-size:13px;color:var(--mut);line-height:1.5}.mu-w b{color:var(--ink);font-size:18px}
.mu-p{border-top:1px solid var(--line);margin-top:12px;padding-top:9px;font-size:13px;color:var(--mut);
 display:flex;justify-content:space-between;gap:8px}.mu-p b{color:var(--ink)}
.big .lg{width:72px;height:72px;border-radius:14px}.big .mu-t{max-width:520px;margin:0 auto}.big .mu-w{font-size:15px}
/* niveles */
.lv{display:inline-block;justify-self:start;font-size:12px;font-weight:700;padding:1px 8px;border-radius:7px;white-space:nowrap}
.lv-Alta{background:#f2f3f5;color:#16181b}.lv-Media{border:1px solid #6b727d;color:var(--ink)}.lv-Baja{background:var(--card2);color:var(--mut)}
/* filas de picks */
.box{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:4px 14px;color:var(--ink)}
.row{display:flex;align-items:center;gap:12px;padding:11px 0;border-top:1px solid var(--line)}.row:first-child{border-top:0}
.row-m{flex:1;min-width:0}.row-m b{font-size:15px}.row-m div{font-size:13px;color:var(--mut);overflow-wrap:anywhere}
.row-r{text-align:right;white-space:nowrap;font-size:13px;color:var(--mut)}.row-r b{font-size:16px;color:var(--ink);margin-right:6px;font-variant-numeric:tabular-nums}
.res{font-weight:700;font-size:13px;width:74px;text-align:right;flex:none}
.res-1{color:var(--ok)}.res-0{color:var(--no)}.res-x{color:var(--mut)}
/* record */
.rec{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;color:var(--ink);height:100%}
.rec.on{border-color:#f2f3f5}
.rec-n{font-size:34px;font-weight:700;line-height:1.1;margin-top:10px}
.rec-s{font-size:13px;color:var(--mut);margin-top:3px;line-height:1.45}
.meter{position:relative;height:6px;border-radius:4px;background:#3a3f47;margin:12px 0 8px}
.meter i{display:block;height:6px;border-radius:4px;background:var(--ok)}
.meter u{position:absolute;top:-3px;width:2px;height:12px;background:#fff}
.side-r{display:grid;grid-template-columns:62px 1fr auto;gap:10px;align-items:center;font-size:14px;padding:9px 0;border-top:1px solid var(--line)}
.side-r:first-of-type{border-top:0}.side-r b{font-size:17px}.side-r small{color:var(--mut);font-size:13px}
/* aciertos por semana */
.wk{display:flex;align-items:flex-end;gap:6px;height:130px;margin-top:10px}
.wk>div{flex:1;max-width:64px;display:flex;flex-direction:column;justify-content:flex-end;height:100%;text-align:center;font-size:11px;color:var(--mut)}
.wk i,.wk s{display:block;width:100%}.wk s{background:#59606b;border-radius:4px 4px 0 0;margin-bottom:2px}
.wk i{background:var(--ok)}.wk i:first-child{border-radius:4px 4px 0 0}.wk span{padding-top:4px}
.key{font-size:12px;color:var(--mut)}.key i{display:inline-block;width:10px;height:10px;border-radius:3px;margin:0 5px 0 12px}
@media (max-width:640px){
 .block-container{padding:.8rem .8rem 3rem}
 .st-key-matchups{grid-template-columns:1fr 1fr;gap:10px}
 .mu{padding:12px 8px 10px}.lg{width:36px;height:36px}.mu-w{font-size:12px}.mu-w b{font-size:15px}
 .mu-p{flex-direction:column;align-items:center;gap:4px;text-align:center}
 .big .lg{width:56px;height:56px}
 .st-key-hf{grid-template-columns:1fr 1fr}
 .side{display:grid;grid-template-columns:repeat(3,1fr);padding:10px 4px}
 .side .side-r{display:flex;flex-direction:column;gap:5px;align-items:center;text-align:center;border-top:0;padding:0}
 .st-key-levels{gap:8px}.rec{padding:10px}.rec-n{font-size:24px}.rec-s{font-size:12px}
 .wk{gap:3px}.wk span{font-size:10px}.row{gap:10px}.res{width:60px}
}
</style>
"""


def when(kickoff_utc, tz: str) -> tuple[str, str]:
    k = pd.Timestamp(kickoff_utc).tz_localize("UTC").tz_convert(tz)
    return f"{T.DAYS.get(k.strftime('%a'), '')} {k.day} {MESES[k.month - 1]}", k.strftime("%H:%M")


def pct(p: float) -> str:
    """Sin redondear hacia arriba: un 64.7% es nivel Media y como "65%" pareceria un error."""
    return f"{int(100 * p + 1e-9)}%"


def chip(lv: str) -> str:
    return f'<span class="lv lv-{lv}">{lv}</span>'


def pick_label(r: dict) -> str:
    if r["market"] == "ganador":
        return f"{r['side']} gana"
    if r["market"] == "spread":
        return f"{r['side']} {T.fmt_line(r['line'])}" if r["line"] else f"{r['side']} PK"
    return f"{r['side']} {r['line']:g}"


def matchup(g: dict, tz: str, top: dict | None = None, hits: tuple[int, int] | None = None, big: bool = False) -> str:
    """Tarjeta de un partido. top: su pick mas probable. hits: (aciertos, picks) si ya se jugo."""
    day, hour = when(g["kickoff_utc"], tz)
    if g["played"]:
        mid = f"<b>{g['away_score']:.0f} - {g['home_score']:.0f}</b><br>Final"
        foot = f"<span>Picks acertados</span><b>{hits[0]} de {hits[1]}</b>" if hits else ""
    else:
        mid = f"{day}<br>{hour}"
        foot = f"<b>{pick_label(top)} · {pct(top['p'])}</b>{chip(level(top['p']))}" if top else ""
    sides = [f"<div>{logo(t)}{nick(t) if big else t}</div>" for t in (g["away_team"], g["home_team"])]
    return (f'<div class="mu {"big" if big else "tap"}" style="--a:{color(g["away_team"])};--h:{color(g["home_team"])}">'
            f'<div class="mu-t">{sides[0]}<div class="mu-w">{mid}</div>{sides[1]}</div>'
            + (f'<div class="mu-p">{foot}</div>' if foot and not big else "") + "</div>")


def _icon(r: dict) -> str:
    # Over/Under no es de un equipo: va el logo del local
    return logo(r["side"] if r["market"] != "total" else r["home_team"], "sm")


def upcoming_rows(rows: list[dict], tz: str) -> str:
    out = []
    for r in rows:
        day, hour = when(r["kickoff_utc"], tz)
        dec = f" · cuota {r['dec']:.2f}" if np.isfinite(r["dec"]) else ""
        out.append(f'<div class="row">{_icon(r)}<div class="row-m"><b>{pick_label(r)}</b>'
                   f'<div>{r["away_team"]} @ {r["home_team"]} · {day} {hour}{dec}</div></div>'
                   f'<div class="row-r"><b>{pct(r["p"])}</b>{chip(level(r["p"]))}</div></div>')
    return f'<div class="box">{"".join(out)}</div>'


def _result(gano) -> str:
    if pd.isna(gano):
        return '<div class="res res-x">Empate</div>'
    return '<div class="res res-1">✓ Acertó</div>' if gano == 1 else '<div class="res res-0">✗ Falló</div>'


def graded_rows(rows: list[dict]) -> str:
    out = []
    for r in rows:
        out.append(f'<div class="row">{_icon(r)}<div class="row-m"><b>{pick_label(r)}</b>'
                   f'<div>S{r["week"]} · {r["away_team"]} {r["away_score"]:.0f} - {r["home_score"]:.0f} {r["home_team"]}</div></div>'
                   f'<div class="row-r"><b>{pct(r["p"])}</b>{chip(r["nivel"])}</div>{_result(r["gano"])}</div>')
    return f'<div class="box">{"".join(out)}</div>'


def graded_prop_rows(rows: list[dict]) -> str:
    """Sin porcentaje por fila, igual que las tarjetas de props: solo el nivel."""
    out = []
    for r in rows:
        td = r["market"] == "anytime_td"
        pick = "Anota TD" if td else f"{r['side']} {r['line']:g} · {MKT_SHORT[r['market']].lower()}"
        real = f"{r['actual']:.0f} TD" if td else f"hizo {fmt(r['actual'], r['market']).removesuffix('.00').removesuffix('.0')}"
        out.append(f'<div class="row"><div class="row-m"><b>{r["player_display_name"]}</b><div>{pick}</div>'
                   f'<div>S{r["week"]} · {r["away_team"]} @ {r["home_team"]} · {real}</div></div>'
                   f'<div class="row-r">{chip(r["nivel"])}</div>{_result(r["gano"])}</div>')
    return f'<div class="box">{"".join(out)}</div>'


def level_card(lv: str, s: dict, on: bool) -> str:
    if not s["n"]:
        body = '<div class="rec-n">—</div><div class="rec-s">Sin picks con estos filtros</div>'
    else:
        money = (f'<br>Apostando $100 a cada uno: <b>{"+" if s["retorno"] >= 0 else "−"}${abs(s["retorno"]):.1f}</b> por pick'
                 if np.isfinite(s["retorno"]) else "")
        body = (f'<div class="rec-n">{100 * s["pct"]:.0f}%</div><div class="rec-s">{s["ok"]} de {s["n"]} acertados</div>'
                f'<div class="meter"><i style="width:{100 * s["pct"]:.1f}%"></i><u style="left:{100 * s["esperado"]:.1f}%"></u></div>'
                f'<div class="rec-s">El modelo esperaba {100 * s["esperado"]:.0f}%{money}</div>')
    return f'<div class="rec tap {"on" if on else ""}">{chip(lv)}<div class="rec-s">{LEVEL_RANGE[lv]}</div>{body}</div>'


def side_record(summ: dict) -> str:
    rows = "".join(f'<div class="side-r">{chip(lv)}<small>{s["ok"]} de {s["n"]} acertados</small>'
                   f'<b>{100 * s["pct"]:.0f}%</b></div>' for lv in LEVELS if (s := summ[lv])["n"])
    return f'<div class="box side">{rows}</div>'


def weekly_chart(d: pd.DataFrame) -> str:
    """Una columna por semana: aciertos abajo, fallos arriba. Los empates no cuentan."""
    w = d[d.gano.notna()].groupby("week").gano.agg(["sum", "size"])
    top = w["size"].max()
    cols = []
    for wk, ok, n in w.itertuples():
        hi, lo = 100 * ok / top, 100 * (n - ok) / top
        cols.append(f'<div title="Semana {wk}: {ok:.0f} de {n} acertados">'
                    + (f'<s style="height:{lo:.1f}px"></s>' if n > ok else "")
                    + (f'<i style="height:{hi:.1f}px"></i>' if ok else "") + f"<span>{wk}</span></div>")
    return (f'<div class="box" style="padding:12px 14px"><div class="key"><i style="background:var(--ok);margin-left:0"></i>Aciertos'
            f'<i style="background:#59606b"></i>Fallos</div><div class="wk">{"".join(cols)}</div>'
            f'<div class="note" style="margin-top:4px">Semana de la temporada</div></div>')
