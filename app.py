"""NFL Picks — interfaz Streamlit.

Ejecutar:  streamlit run app.py
"""
import json
import os
import re
import socket

import numpy as np
import pandas as pd
import streamlit as st

from nflapp.config import PROCESSED, RESULTS, RAW
from nflapp.data.stadiums import stadium_table
from nflapp.data.weather import forecast_for_games
from nflapp import predict as P
from nflapp.models.game_model import QB_WEIGHT
from nflapp import ui_text as T
from nflapp import props_ui as PU
from nflapp.odds import OddsClient, flatten_game_lines, flatten_props, name_key, decimal_to_american

st.set_page_config(page_title="NFL Picks", layout="wide")


# ------------------------------------------------------------------ móvil
def detect_mobile() -> bool:
    """Vista móvil automática por el navegador (User-Agent). Se puede forzar con
    ?vista=movil o ?vista=pc en la URL, y luego con el interruptor de Ajustes."""
    q = st.query_params.get("vista", "")
    if q in ("movil", "pc"):
        return q == "movil"
    ua = st.context.headers.get("User-Agent", "") or ""
    return bool(re.search(r"Mobi|Android|iPhone|iPod", ua))


def lan_url() -> str | None:
    """URL de esta PC en la red local, para abrir la app desde el celular.
    El socket UDP no manda nada: solo sirve para que el sistema diga qué IP usaría."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:
            sk.connect(("10.255.255.255", 1))
            ip = sk.getsockname()[0]
    except OSError:
        return None
    if ip.startswith("127."):
        return None
    return f"http://{ip}:{st.get_option('server.port')}"


def running_locally() -> bool:
    host = (st.context.headers.get("Host", "") or "").split(":")[0]
    return host in ("localhost", "127.0.0.1") or host.startswith(("192.168.", "10.", "172."))


def qr_svg(text: str) -> str | None:
    try:
        import segno
    except ImportError:
        return None
    return segno.make(text, error="m").svg_inline(scale=5, border=3, dark="#000000", light="#ffffff")


def secret(name: str) -> str:
    """Variable de entorno o, en Streamlit Cloud, st.secrets."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name, ""))
    except Exception:
        return ""


if "mobile" not in st.session_state:
    st.session_state.mobile = detect_mobile()
MOBILE = st.session_state.mobile
MOBILE_CSS = """
<style>
.block-container{padding:0.6rem 0.7rem 3rem 0.7rem !important}
h3{font-size:1.15rem !important}
[data-testid="stTabs"] button p{font-size:15px}
</style>
"""
if MOBILE:
    st.markdown(MOBILE_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ cache
@st.cache_data(show_spinner="Cargando datos...")
def load_all():
    g, tg, pg = P.load()
    bt = pd.read_parquet(RESULTS / "backtest" / "game_predictions.parquet")
    inj_path = sorted((RAW / "injuries").glob("injuries_*.parquet")) if (RAW / "injuries").exists() else []
    inj = pd.read_parquet(inj_path[-1]) if inj_path else None
    return g, tg, pg, bt, inj


@st.cache_data(show_spinner=False)
def load_rosters():
    ro_path = sorted((RAW / "rosters").glob("roster_weekly_*.parquet")) if (RAW / "rosters").exists() else []
    return pd.read_parquet(ro_path[-1]) if ro_path else None


@st.cache_data(ttl=1800, show_spinner="Consultando pronóstico del clima (Open-Meteo)...")
def get_weather(target: pd.DataFrame):
    return forecast_for_games(target, stadium_table())


@st.cache_data(show_spinner="Calculando líneas...")
def get_picks(target, weather, now):
    g, tg, pg, bt, inj = load_all()
    out, gm, meta = P.game_picks(g, tg, target, weather, bt, now=now)
    return out, gm.ratings(), meta


@st.cache_resource(show_spinner="Proyectando props (tarda ~10 s)...")
def get_props(target_key, _target, _weather, now):
    g, tg, pg, bt, inj = load_all()
    return P.props_projections(pg, g, _target, _weather, inj, now=now, rosters=load_rosters())


def wx_label(r):
    if r.get("indoor", 0) == 1:
        return "Techado"
    if str(r.get("source", "")) not in ("open-meteo",):
        return "sin pronóstico (supuesto neutro)"
    parts = [f"{r.get('temp_f', np.nan):.0f}°F", f"viento {r.get('wind_mph', np.nan):.0f} mph"]
    if r.get("wet", 0) >= 0.15:
        parts.append(f"lluvia {100 * r['wet']:.0f}%")
    if r.get("snow", 0) >= 0.15:
        parts.append("nieve")
    return " · ".join(parts)


# ------------------------------------------------------------------ controles
# En PC van en la barra lateral. En el celular la barra queda escondida tras un
# botón, así que la jornada va arriba a la vista y lo demás en un desplegable.
g, tg, pg, bt, inj = load_all()
if MOBILE:
    st.markdown("### NFL Picks")
    top = st.container()
    ctl = st.expander("Ajustes")
else:
    st.sidebar.title("NFL Picks")
    top = ctl = st.sidebar
upc = g[~g.played]
weeks = upc[["season", "week"]].drop_duplicates().sort_values(["season", "week"])
opts = [f"{s} · semana {w}" for s, w in weeks.itertuples(index=False)]
if not opts:
    st.error("No hay partidos pendientes en los datos. Usa 'Actualizar datos'.")
    st.stop()
# Si a la semana en curso solo le queda un partido (el lunes por la noche), abrir en la siguiente.
only_one_left = len(opts) > 1 and (upc.week == weeks.week.iloc[0]).sum() <= 1
choice = top.selectbox("Jornada", opts, index=int(only_one_left), label_visibility="collapsed" if MOBILE else "visible")
season, week = [int(x) for x in choice.replace(" · semana ", " ").split()]
target = P.upcoming(g, season, week)
target = target[~target.played]
now = pd.Timestamp.utcnow().tz_localize(None).normalize()
use_fc = ctl.toggle("Usar pronóstico del clima en vivo", value=True,
                           help="Open-Meteo, sin clave. Requiere internet. Horizonte 16 días.")
tz = ctl.text_input("Zona horaria", value="America/Mexico_City")
min_ev = ctl.slider("EV mínimo para marcar pick", 0.0, 0.10, 0.03, 0.01)
api_key = ctl.text_input("The Odds API key (opcional)", type="password", value=secret("ODDS_API_KEY"))
ctl.toggle("Vista móvil", key="mobile", help="Se activa sola en el celular. Tarjetas en vez de tablas anchas.")

if not MOBILE and running_locally():
    url = lan_url()
    if url:
        with st.sidebar.expander("Abrir en el celular"):
            svg = qr_svg(url)
            if svg:
                st.markdown(f'<div style="text-align:center">{svg}</div>', unsafe_allow_html=True)
            st.markdown(f"Escanea el QR o abre **{url}** en el navegador del celular. "
                        "Tiene que estar en el mismo Wi-Fi que esta PC y la PC con la app abierta.")
            st.caption("Si no carga: en Windows permite Python en redes privadas cuando aparezca el aviso "
                       "del firewall (o en Firewall de Windows > Permitir una aplicación).")

weather = None
if use_fc:
    try:
        weather = get_weather(target[["game_id", "stadium_id", "gameday", "gametime", "roof"]])
        bad = weather.source.astype(str).str.startswith("error") if "source" in weather else pd.Series([], dtype=bool)
        if bad.any():
            ctl.warning(f"Clima no disponible para {bad.sum()} partidos (fuera de horizonte o sin red).")
            weather = weather[~bad]
    except Exception as e:
        ctl.error(f"Sin pronóstico: {e}")
        weather = None

picks, ratings, meta = get_picks(target, weather, now)

TABS = (["Partidos", "Props", "Tabla", "Clima", "Modelo", "Datos"] if MOBILE else
        ["Partidos", "Props (detalle)", "Tabla completa", "Clima", "Modelo y backtest", "Actualizar datos"])
tab_g, tab_p, tab_j, tab_c, tab_m, tab_d = st.tabs(TABS)
PROJ_COLS = ["game_id", "market", "nota_bajas", "proj", "player_id", "player_display_name", "team", "position"]
try:
    proj, models = get_props(f"{season}-{week}-{use_fc}", target, weather, now)
except ValueError:
    # Pasa si los datos están desfasados (p. ej. la jornada ya se jugó pero no se han
    # bajado los resultados): no hay jugadores que proyectar. Mejor avisar que tumbar la app.
    proj, models = pd.DataFrame(columns=PROJ_COLS), {}
    st.warning("No se pudieron proyectar props para esta jornada. Actualiza los datos (pestaña Datos).")

# ------------------------------------------------------------------ PARTIDOS (vista principal)
def game_alerts(r, inj_df):
    out = []
    if inj_df is not None and len(inj_df):
        q = inj_df[(inj_df.season == season) & (inj_df.week == week) & (inj_df.position == "QB") &
                   inj_df.team.isin([r["home_team"], r["away_team"]]) &
                   inj_df.report_status.isin(["Out", "Doubtful", "Questionable"])]
        for x in q.itertuples():
            out.append(f"QB {x.full_name} ({x.team}): {ESTADO.get(x.report_status, x.report_status)}")
    qb = proj[(proj.game_id == r["game_id"]) & (proj.market == "passing_yards") & (proj.nota_bajas != "")]
    for x in qb.itertuples():
        out.append(f"QB {x.team}: juega {x.player_display_name} ({x.nota_bajas})")
    for s in ("home", "away"):
        dq = r.get(f"{s}_qb_delta", 0) or 0
        if abs(dq) >= 1.5:
            out.append(f"{r[f'{s}_team']}: cambio de QB reciente, el modelo le {'suma' if dq > 0 else 'quita'} "
                       f"{abs(dq) * QB_WEIGHT:.1f} pts")
    if r.get("indoor", 0) != 1 and str(r.get("source", "")) == "open-meteo":
        if r.get("wind_mph", 0) >= 15:
            out.append(f"viento fuerte ({r['wind_mph']:.0f} mph)")
        if r.get("wet", 0) >= 0.4:
            out.append(f"{'nieve' if r.get('snow', 0) >= 0.5 * r['wet'] else 'lluvia'} probable ({100 * r['wet']:.0f}%)")
    elif r.get("indoor", 0) != 1:
        out.append("sin pronóstico del clima todavía")
    return out


ESTADO = {"Out": "fuera", "Doubtful": "dudoso", "Questionable": "en duda"}
with tab_g:
    st.markdown(T.CSS, unsafe_allow_html=True)
    recs = picks.sort_values("kickoff_utc").to_dict("records")
    names = {r["game_id"]: f"{r['away_team']} @ {r['home_team']}" for r in recs}
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    pick_game = c1.selectbox("Partido", ["Todos"] + list(names), format_func=lambda x: names.get(x, x))
    only_picks = c2.toggle("Solo partidos con pick", value=False)
    how = ("El porcentaje es la probabilidad de que pase según el modelo. Confianza: Alta 65%+, Media 55-65%, "
           "Baja menos de 55%. EV = ganancia media por cada $100 apostados a esa cuota.")
    if MOBILE:
        with st.expander("Cómo leer las tarjetas"):
            st.caption(how)
    else:
        st.caption(how)
    now_utc = pd.Timestamp.utcnow().tz_localize(None)
    meses = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
    for r in recs:
        if pick_game != "Todos" and r["game_id"] != pick_game:
            continue
        if only_picks and T.best_market(r, min_ev) is None:
            continue
        k = pd.Timestamp(r["kickoff_utc"]).tz_localize("UTC").tz_convert(tz)
        when = f"{T.DAYS.get(k.strftime('%a'), '')} {k.day} de {meses[k.month - 1]} · {k.strftime('%H:%M')}"
        st.markdown(T.game_card(r, when, now_utc >= pd.Timestamp(r["kickoff_utc"]), game_alerts(r, inj), min_ev),
                    unsafe_allow_html=True)
        st.caption(f"Clima: {T.weather_sentence(r)}")
        gp = proj[proj.game_id == r["game_id"]]
        if len(gp):
            with st.expander(f"Props de {names[r['game_id']]}" + ("" if MOBILE else " (principales; todos en la pestaña Props)")):
                top_p = pd.concat([gp[gp.market == m].nlargest(n, "proj") for m, n in
                                 [("passing_yards", 2), ("rushing_yards", 2), ("receiving_yards", 4), ("receptions", 3),
                                  ("anytime_td", 4), ("kicking_points", 2)]])
                PU.render_table(top_p, models, pg, key=f"g-{r['game_id']}", mobile=MOBILE,
                                lines=st.session_state.get("prop_lines", {}).get(r["game_id"]))

# ------------------------------------------------------------------ JORNADA
with tab_j:
    st.subheader(f"Líneas del partido — {choice}")
    rows = []
    for r in picks.to_dict("records"):
        hs = f"{r['home_team']} {-r['spread_line']:+.1f}" if np.isfinite(r.get("spread_line", np.nan)) else "—"
        best = []
        for k, lab in [("ev_home_spread", f"{r['home_team']} {-r['spread_line']:+.1f}"),
                       ("ev_away_spread", f"{r['away_team']} {r['spread_line']:+.1f}"),
                       ("ev_over", f"Over {r['total_line']}"), ("ev_under", f"Under {r['total_line']}"),
                       ("ev_home_ml", f"{r['home_team']} ML"), ("ev_away_ml", f"{r['away_team']} ML")]:
            v = r.get(k, np.nan)
            if np.isfinite(v) and v >= min_ev:
                best.append(f"{lab} ({100 * v:+.1f}%)")
        rows.append({
            "Partido": f"{r['away_team']} @ {r['home_team']}",
            "Kickoff": pd.Timestamp(r["kickoff_utc"]).tz_localize("UTC").tz_convert(tz).strftime("%a %d %H:%M"),
            "Spread mercado": hs,
            "Margen modelo (local)": round(r["model_margin"], 1),
            "P(local cubre)": r.get("p_home_cover"),
            "Total mercado": r.get("total_line"),
            "Total justo": round(r["fair_total"], 1),
            "Ajuste clima (pts)": round(r["weather_adj_total"], 1),
            "P(over)": r.get("p_over"),
            "P(local gana)": r["p_home_win"],
            "P mercado (sin vig)": r.get("market_p_home"),
            "Clima": wx_label(r),
            "Picks (EV)": ", ".join(best) or "—",
        })
    df = pd.DataFrame(rows)
    if MOBILE:
        # En el celular solo lo que cabe; el resto está en las tarjetas de Partidos.
        df = df[["Partido", "Spread mercado", "P(local cubre)", "Total mercado", "Total justo", "P(over)", "Picks (EV)"]]
    pct_cols = [c for c in ["P(local cubre)", "P(over)", "P(local gana)", "P mercado (sin vig)"] if c in df]
    st.dataframe(df.style.format({c: "{:.1%}" for c in pct_cols}, na_rep="—"), width="stretch", hide_index=True,
                 column_config={"Partido": st.column_config.TextColumn(pinned=True)})
    st.caption("Las líneas de mercado vienen de nflverse (consenso, se actualizan al bajar datos). "
               "El spread justo = mercado + λ·(modelo − mercado); en el backtest λ≈0, así que el "
               "valor en spreads viene casi solo de comparar precios entre casas y de los números clave. "
               "En totales el clima sí mueve la línea justa.")

    if api_key:
        st.markdown("#### Line shopping (precios en vivo de The Odds API)")
        try:
            cli = OddsClient(api_key)
            br = pd.DataFrame(flatten_game_lines(cli.game_lines()))
            priced = P.price_book_lines(picks, br, meta["dist_margin"], meta["dist_total"])
            if priced.empty:
                st.info("Sin precios para esta jornada.")
            else:
                priced["americano"] = priced.decimal.map(decimal_to_american)
                st.dataframe(priced[priced.ev >= min_ev].style.format({"p_win": "{:.1%}", "ev": "{:+.1%}",
                                                                       "kelly_1/4": "{:.2%}"}),
                             width="stretch", hide_index=True)
                st.caption(f"Créditos restantes: {cli.remaining}")
        except Exception as e:
            st.error(str(e))

# ------------------------------------------------------------------ CLIMA
with tab_c:
    st.subheader("Clima por partido")
    cols = (["away_team", "home_team", "temp_f", "wind_mph", "wet", "weather_adj_total"] if MOBILE else
            ["away_team", "home_team", "roof", "indoor", "temp_f", "wind_mph", "precip_in", "wet", "snow",
             "weather_adj_total", "weather_pts_total"])
    show = picks[[c for c in cols if c in picks]].rename(columns={
        "temp_f": "Temp °F", "wind_mph": "Viento mph", "precip_in": "Lluvia in/h", "wet": "P(mojado)",
        "snow": "Nieve", "weather_adj_total": "Ajuste vs mercado (pts)", "weather_pts_total": "Efecto físico (pts)"})
    st.dataframe(show.round(2), width="stretch", hide_index=True)
    st.markdown("""
**Cómo leer esto.** Hay dos efectos distintos del clima:

* **Efecto físico**: cuántos puntos quita el clima al total en promedio, controlando por la calidad de los equipos.
* **Ajuste vs mercado**: cuánto *no* incorpora la línea de cierre. Es lo que importa para apostar.
  El mercado sí baja los totales con viento y lluvia, pero históricamente se queda corto.

`P(mojado)` es la probabilidad de lluvia/nieve durante el partido según el pronóstico. El modelo multiplica
el efecto de la lluvia por esa probabilidad: un 40% de lluvia no se trata como lluvia segura.
Los domos y techos cerrados se anulan; un techo retráctil se asume cerrado si hay lluvia probable o frío.
""")
    wxt = pd.DataFrame([{"variable": k.replace("clima_", ""), "ajuste vs mercado (pts total)": v}
                        for k, v in meta["market_total"].items() if k.startswith("clima_")])
    fis = pd.DataFrame(meta["model"]["weather"])
    c1, c2 = st.columns(2)
    c1.markdown("**Efecto físico estimado** (12 temporadas, efectos fijos equipo-temporada)")
    c1.dataframe(fis.round(3), hide_index=True)
    c2.markdown("**Lo que el mercado no descuenta** (regresión ridge sobre residuo de la línea)")
    c2.dataframe(wxt.round(3), hide_index=True)
    st.caption("wet = balón mojado (0-1), heavy = lluvia moderada/fuerte, wind = mph por encima de 10, "
               "cold = °F por debajo de 40.")

# ------------------------------------------------------------------ PROPS
with tab_p:
    if not MOBILE:
        st.subheader("Player props")
    game_fmt = lambda x: x.split("_", 2)[2].replace("_", " @ ")
    if MOBILE:
        # Un mercado a la vez: con todos juntos serían ~100 tarjetas por partido.
        gsel = st.selectbox("Partido", picks.game_id, format_func=game_fmt)
        mks = [st.selectbox("Mercado", PU.ORDER, format_func=lambda m: PU.MKT_SHORT[m])]
        only_lean = st.toggle("Ocultar neutrales", value=False)
    else:
        c1, c2, c3 = st.columns([2, 2, 1])
        gsel = c1.selectbox("Partido", picks.game_id, format_func=game_fmt)
        mks = c2.multiselect("Mercados", PU.ORDER, default=PU.ORDER, format_func=lambda m: PU.MKT_SHORT[m])
        only_lean = c3.toggle("Ocultar neutrales", value=False)
    sub = proj[(proj.game_id == gsel) & proj.market.isin(mks)]
    if only_lean:
        sub = sub[[PU.lean(rw, models)[0] != "Neutral" for rw in sub.to_dict("records")]]
    PU.render_table(sub, models, pg, key="tab", mobile=MOBILE,
                    lines=st.session_state.get("prop_lines", {}).get(gsel))

    if api_key and st.button("Traer props en vivo de este partido (gasta créditos)", width="stretch" if MOBILE else "content"):
        try:
            cli = OddsClient(api_key)
            evs = pd.DataFrame(cli.events())
            r = picks[picks.game_id == gsel].iloc[0]
            from nflapp.odds import TEAMS
            evs["h"], evs["a"] = evs.home_team.map(TEAMS), evs.away_team.map(TEAMS)
            e = evs[(evs.h == r.home_team) & (evs.a == r.away_team)]
            if e.empty:
                st.warning("Evento no encontrado en The Odds API.")
            else:
                rows = pd.DataFrame(flatten_props(cli.event_props(e.id.iloc[0])))
                pj = proj[proj.game_id == gsel].assign(name_key=lambda d: d.player_display_name.map(name_key))
                m = rows.merge(pj[["name_key", "market", "player_id", "proj"]], on=["name_key", "market"], how="inner")
                m["side"] = m.side.replace({"yes": "over", "no": "under"})
                m["line"] = m.line.fillna(0.5).astype(float)
                # linea mas comun entre casas y, en esa linea, la mejor cuota de cada lado
                lines = {}
                for (pid, mk), d in m.groupby(["player_id", "market"]):
                    L = d.line.mode().iloc[0]
                    dd = d[d.line == L]
                    best = lambda s: dd[dd.side == s].decimal.max() if (dd.side == s).any() else None
                    lines[(pid, mk)] = (L, best("over"), best("under"))
                st.session_state.setdefault("prop_lines", {})[gsel] = lines
                out = []
                for (pid, mk), (L, do, du) in lines.items():
                    x = pj[(pj.player_id == pid) & (pj.market == mk)].iloc[0]
                    pr = P.price_prop(models, mk, x.proj, L, do, du)
                    for side, dec in [("Over", do), ("Under", du)]:
                        if dec:
                            out.append({"Jugador": x.player_display_name, "Mercado": PU.MKT_SHORT[mk], "Línea": L,
                                        "Lado": side, "Mejor cuota": dec, "Proyección": round(x.proj, 1),
                                        "EV": pr.get(f"ev_{side.lower()}")})
                out = pd.DataFrame(out).sort_values("EV", ascending=False)
                st.markdown("**Mejores precios en vivo** (la tabla de arriba ya usa estas líneas)")
                st.dataframe(out.style.format({"EV": "{:+.1%}"}), width="stretch", hide_index=True)
                st.caption(f"Sin emparejar (nombre ambiguo o sin historial): {len(rows) - len(m)} filas. Créditos: {cli.remaining}")
        except Exception as e:
            st.error(str(e))

# ------------------------------------------------------------------ MODELO
with tab_m:
    st.subheader("Ratings actuales (puntos por partido vs. equipo promedio)")
    st.dataframe(ratings.round(2), width="stretch", hide_index=True)
    st.caption("ataque: puntos que anota por encima de la media. defensa_permite: puntos que permite "
               "por encima de la media (negativo = buena defensa). neto = ataque − defensa_permite.")
    rep = RESULTS / "backtest" / "game_report.json"
    if rep.exists():
        st.markdown("#### Backtest walk-forward del modelo de partido")
        r = json.loads(rep.read_text())
        st.json({k: v for k, v in r.items() if "edges" not in k})
    sc = RESULTS / "backtest" / "props_scores.csv"
    if sc.exists():
        st.markdown("#### Props: modelo nuevo vs método V3 (Brier, menor = mejor)")
        st.dataframe(pd.read_csv(sc).round(4), width="stretch", hide_index=True)
    wx = RESULTS / "backtest" / "weather_totals.csv"
    if wx.exists():
        st.markdown("#### Totales ajustados por clima (walk-forward 2018-2026, clima observado)")
        st.dataframe(pd.read_csv(wx).round(3), width="stretch", hide_index=True)

# ------------------------------------------------------------------ DATOS
with tab_d:
    st.write("Baja solo la temporada actual (~20 MB, menos de un minuto), reconstruye los datos y rehace el backtest de partidos.")
    full = st.checkbox("Descarga completa (todas las temporadas, ~400 MB)", value=False)
    if st.button("Actualizar ahora"):
        from nflapp.cli import update
        with st.status("Actualizando...", expanded=True) as s:
            update(full=full, log=st.write)
            s.update(label="Listo", state="complete")
        st.cache_data.clear(); st.cache_resource.clear()
        st.rerun()
