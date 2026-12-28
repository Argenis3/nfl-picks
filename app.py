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

from nflapp import history as H
from nflapp import home_ui as HU
from nflapp.config import PROCESSED, RESULTS, RAW
from nflapp.data.stadiums import stadium_table
from nflapp.data.weather import forecast_for_games
from nflapp import predict as P
from nflapp.models.game_model import QB_WEIGHT
from nflapp import ui_text as T
from nflapp import props_ui as PU
from nflapp.odds import OddsClient, flatten_game_lines, flatten_props, name_key, decimal_to_american

st.set_page_config(page_title="NFL Picks", layout="wide", initial_sidebar_state="collapsed")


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
st.session_state.setdefault("page", "Inicio")
st.session_state.setdefault("game", None)
st.markdown(HU.CSS + T.CSS, unsafe_allow_html=True)


def go(page: str, game: str | None = None):
    """Callback de navegacion: corre antes del rerun, asi la pagina nueva sale a la primera."""
    st.session_state.page, st.session_state.game = page, game


def title(text: str, extra: str = ""):
    st.markdown(f'<div class="h">{text}<span>{extra}</span></div>', unsafe_allow_html=True)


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


@st.cache_data(show_spinner="Cargando historial...")
def get_history():
    g, tg, pg, bt, inj = load_all()
    return H.load_games(g, bt), H.load_props(g, pg)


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


# ------------------------------------------------------------------ barra superior
# Marca, jornada, secciones y ajustes. Los ajustes viven en un popover que se dibuja en
# todas las paginas: Streamlit olvida el valor de un widget que deja de dibujarse.
g, tg, pg, bt, inj = load_all()
now_utc = pd.Timestamp.now("UTC").tz_localize(None)
now = now_utc.normalize()
upc = g[~g.played]
weeks = upc[["season", "week"]].drop_duplicates().sort_values(["season", "week"])
opts = [f"{s} · semana {w}" for s, w in weeks.itertuples(index=False)]
if not opts:
    st.error("No hay partidos pendientes en los datos. Usa 'Actualizar datos'.")
    st.stop()
# Abre en la primera semana que todavia tenga al menos dos partidos por empezar. Se mira la
# hora y no solo `played`, porque los marcadores del domingo no llegan hasta el martes.
left = [((upc.season == s) & (upc.week == w) & (upc.kickoff_utc > now_utc)).sum() for s, w in weeks.itertuples(index=False)]
default = next((i for i, n in enumerate(left) if n >= 2), next((i for i, n in enumerate(left) if n), 0))

PAGES = ["Inicio", "Historial", "Props", "Más"]
if MOBILE:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown('<div class="brand">NFL Picks</div>', unsafe_allow_html=True)
        cfg = st.container(key="cfg").popover("Ajustes")
    pick_wk = nav = st.container()
else:
    c1, pick_wk, nav, c4 = st.columns([1.3, 1.7, 4.2, 1], vertical_alignment="center")
    c1.markdown('<div class="brand">NFL Picks</div>', unsafe_allow_html=True)
    cfg = c4.container(key="cfg").popover("Ajustes")
choice = pick_wk.selectbox("Jornada", opts, index=default, label_visibility="collapsed",
                           on_change=go, args=("Inicio",))
with nav.container(horizontal=True, gap="small"):
    for name in PAGES:
        on = "on-" if st.session_state.page == name else ""
        st.container(key=f"nav-{on}{name.lower()}", width="content").button(name, key=f"b-{name}", on_click=go, args=(name,))
with cfg:
    use_fc = st.toggle("Usar pronóstico del clima en vivo", value=True,
                       help="Open-Meteo, sin clave. Requiere internet. Horizonte 16 días.")
    tz = st.text_input("Zona horaria", value="America/Mexico_City")
    min_ev = st.slider("EV mínimo para marcar pick", 0.0, 0.10, 0.03, 0.01)
    api_key = st.text_input("The Odds API key (opcional)", type="password", value=secret("ODDS_API_KEY"))
    st.toggle("Vista móvil", key="mobile", help="Se activa sola en el celular. Tarjetas en vez de tablas anchas.")
    if not MOBILE and running_locally():
        url = lan_url()
        if url:
            with st.container():
                st.markdown("**Abrir en el celular**")
                svg = qr_svg(url)
                if svg:
                    st.markdown(f'<div style="text-align:center">{svg}</div>', unsafe_allow_html=True)
                st.markdown(f"Escanea el QR o abre **{url}** en el navegador del celular. "
                            "Tiene que estar en el mismo Wi-Fi que esta PC y la PC con la app abierta.")
                st.caption("Si no carga: en Windows permite Python en redes privadas cuando aparezca el aviso "
                           "del firewall (o en Firewall de Windows > Permitir una aplicación).")

season, week = [int(x) for x in choice.replace(" · semana ", " ").split()]
week_games = P.upcoming(g, season, week)          # toda la jornada, con lo ya jugado
target = week_games[~week_games.played]

weather = None
if use_fc:
    try:
        weather = get_weather(target[["game_id", "stadium_id", "gameday", "gametime", "roof"]])
        bad = weather.source.astype(str).str.startswith("error") if "source" in weather else pd.Series([], dtype=bool)
        if bad.any():
            st.warning(f"Clima no disponible para {bad.sum()} partidos (fuera de horizonte o sin red).")
            weather = weather[~bad]
    except Exception as e:
        st.error(f"Sin pronóstico: {e}")
        weather = None

picks, ratings, meta = get_picks(target, weather, now)
# La misma eleccion de lado que se califica en el historial (history.game_rows).
week_rows = H.game_rows(picks)
hist_g, hist_p = get_history()
hist_season = hist_g[hist_g.season == season]

PROJ_COLS = ["game_id", "market", "nota_bajas", "proj", "player_id", "player_display_name", "team", "position"]
ESTADO = {"Out": "fuera", "Doubtful": "dudoso", "Questionable": "en duda"}


def props_or_warn():
    """Las proyecciones tardan ~10 s: solo se piden en las paginas que las usan."""
    try:
        return get_props(f"{season}-{week}-{use_fc}", target, weather, now)
    except ValueError:
        # Pasa si los datos estan desfasados (p. ej. la jornada ya se jugo pero no se han
        # bajado los resultados): no hay jugadores que proyectar. Mejor avisar que tumbar la app.
        st.warning("No se pudieron proyectar props para esta jornada. Actualiza los datos (Más > Datos).")
        return pd.DataFrame(columns=PROJ_COLS), {}


def game_alerts(r, inj_df, proj):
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


# ------------------------------------------------------------------ INICIO
def page_home():
    # En el celular el resumen del historial va primero: abajo quedaria tras 16 partidos.
    if MOBILE:
        record, main, side = st.container(), st.container(), st.container()
    else:
        main, side = st.columns([2.6, 1], gap="large")
        record = side.container()
    with record:
        title("Historial", f"temporada {season}")
        if len(hist_season):
            st.markdown(HU.side_record(H.summary(hist_season)), unsafe_allow_html=True)
            st.button("Ver todos los picks", on_click=go, args=("Historial",), width="stretch")
        else:
            st.caption("Aparece cuando se juegue la primera semana.")
    with main:
        title(f"Partidos de la semana {week}", f"{len(week_games)} partidos")
        done = hist_season[hist_season.week == week]
        with st.container(key="matchups"):
            for r in week_games.sort_values("kickoff_utc").to_dict("records"):
                gid = r["game_id"]
                mine = week_rows[week_rows.game_id == gid]
                top = mine.loc[mine.p.idxmax()].to_dict() if len(mine) else None
                x = done[(done.game_id == gid) & done.gano.notna()]
                with st.container(key=f"tap-{gid}"):
                    st.markdown(HU.matchup(r, tz, top, (int(x.gano.sum()), len(x)) if len(x) else None),
                                unsafe_allow_html=True)
                    st.button(f"Ver {r['away_team']} en {r['home_team']}", key=f"go-{gid}", on_click=go, args=("Partido", gid))
    with side:
        best = [(b, r) for r in picks.to_dict("records") if (b := T.best_market(r, min_ev))]
        title("Con ventaja en la cuota")
        if best:
            for (ev_, label, dec), r in sorted(best, key=lambda x: -x[0][0]):
                st.markdown(f'<div class="box"><div class="row"><div class="row-m"><b>{label}</b>'
                            f'<div>{r["away_team"]} @ {r["home_team"]} · cuota {dec:.2f}</div></div>'
                            f'<div class="row-r"><b>{100 * ev_:+.1f}%</b>EV</div></div></div>', unsafe_allow_html=True)
        else:
            st.caption(f"Ningún pick de la semana llega a {100 * min_ev:.0f}% de EV.")
    with main:
        high = week_rows[(week_rows.p >= 0.65) & (week_rows.kickoff_utc > now_utc)].sort_values("p", ascending=False)
        title("Picks de probabilidad alta", "65% o más")
        if len(high):
            st.markdown(HU.upcoming_rows(high.to_dict("records"), tz), unsafe_allow_html=True)
        else:
            st.caption("Esta semana no hay picks de 65% o más.")


# ------------------------------------------------------------------ PARTIDO
def page_game(gid: str):
    r0 = week_games[week_games.game_id == gid].iloc[0].to_dict()
    st.button("Volver a los partidos", icon=":material/arrow_back:", type="tertiary", on_click=go, args=("Inicio",))
    st.markdown(HU.matchup(r0, tz, big=True), unsafe_allow_html=True)
    if r0["played"]:
        title("Cómo salieron los picks")
        st.markdown(HU.graded_rows(hist_g[hist_g.game_id == gid].to_dict("records")), unsafe_allow_html=True)
        return
    r = picks[picks.game_id == gid].iloc[0].to_dict()
    left_, right = (st.container(), st.container()) if MOBILE else st.columns([1.7, 1], gap="large")
    proj, models = props_or_warn()
    left_.markdown(T.game_card(r, now_utc >= r0["kickoff_utc"], game_alerts(r, inj, proj), min_ev), unsafe_allow_html=True)
    with right:
        title("Picks parecidos", f"temporada {season}")
        lines = []
        for x in week_rows[week_rows.game_id == gid].to_dict("records"):
            lv = H.level(x["p"])
            s = H.summary(hist_season[hist_season.market == x["market"]])[lv] if len(hist_season) else {"n": 0}
            if s["n"]:
                lines.append(f'<div class="row"><div class="row-m"><b>{HU.pick_label(x)}</b><div>{x["market"].capitalize()} con '
                             f'probabilidad {lv.lower()}: {s["ok"]} de {s["n"]}</div></div>'
                             f'<div class="row-r"><b>{100 * s["pct"]:.0f}%</b></div></div>')
        st.markdown(f'<div class="box">{"".join(lines)}</div>' if lines else "Sin picks parecidos todavía.", unsafe_allow_html=True)
        title("Clima")
        st.markdown(f'<div class="note">{T.weather_sentence(r)}</div>', unsafe_allow_html=True)
    title("Props principales")
    gp = proj[proj.game_id == gid]
    if gp.empty:
        st.caption("Todavía no hay props para este partido.")
        return
    top_p = pd.concat([gp[gp.market == m].nlargest(n, "proj") for m, n in
                       [("passing_yards", 2), ("rushing_yards", 2), ("receiving_yards", 4), ("receptions", 3),
                        ("anytime_td", 4), ("kicking_points", 2)]])
    PU.render_table(top_p, models, pg, key=f"g-{gid}", mobile=MOBILE,
                    lines=st.session_state.get("prop_lines", {}).get(gid))


# ------------------------------------------------------------------ HISTORIAL
MK_GAME = {"ganador": "Ganador", "spread": "Spread", "total": "Total"}


def page_history():
    title("Historial de picks")
    st.session_state.setdefault("lv", "Alta")
    f = st.container(key="hf")
    kind = f.selectbox("Tipo", ["Partidos", "Props"])
    d = hist_g if kind == "Partidos" else hist_p
    seasons = sorted(d.season.unique(), reverse=True)
    sea = f.selectbox("Temporada", [*seasons, "Todas"])
    names = MK_GAME if kind == "Partidos" else PU.MKT_SHORT
    mk = f.selectbox("Mercado", ["Todos", *[m for m in names if (d.market == m).any()]], format_func=lambda m: names.get(m, m))
    res = f.selectbox("Resultado", ["Todos", "Acertados", "Fallados"])
    if sea != "Todas":
        d = d[d.season == sea]
    if mk != "Todos":
        d = d[d.market == mk]
    summ = H.summary(d)
    with st.container(key="levels"):
        for lv in H.LEVELS:
            with st.container(key=f"tap-lv-{lv}"):
                st.markdown(HU.level_card(lv, summ[lv], st.session_state.lv == lv), unsafe_allow_html=True)
                st.button(f"Ver picks de probabilidad {lv.lower()}", key=f"lv-{lv}",
                          on_click=lambda v=lv: st.session_state.update(lv=v, shown=40))
    lv = st.session_state.lv
    x = d[d.nivel == lv]
    if x.empty:
        st.info("No hay picks de este nivel con esos filtros.")
        return
    if sea != "Todas" and x.gano.notna().any():
        title("Aciertos por semana", f"probabilidad {lv.lower()}")
        st.markdown(HU.weekly_chart(x), unsafe_allow_html=True)
    if res != "Todos":
        x = x[x.gano == (1 if res == "Acertados" else 0)]
    title("Picks", f"{len(x)} de probabilidad {lv.lower()}")
    n = st.session_state.get("shown", 40)
    if len(x):
        draw = HU.graded_rows if kind == "Partidos" else HU.graded_prop_rows
        st.markdown(draw(x.head(n).to_dict("records")), unsafe_allow_html=True)
    if len(x) > n:
        st.button("Ver más", on_click=lambda: st.session_state.update(shown=n + 40), width="stretch")
    with st.expander("De dónde sale este historial"):
        saved = int((d.origen == "guardado").sum())
        st.markdown(
            f"**{saved}** de estos picks se guardaron antes del partido; los otros **{len(d) - saved}** son reconstruidos: "
            "el modelo se corre como si fuera esa semana, solo con partidos anteriores. Los reconstruidos usan la línea "
            "de cierre y el clima que hubo, no el pronóstico, así que los totales pueden salir algo mejor que en vivo. "
            "Desde ahora cada actualización automática guarda los picks antes de que empiecen los partidos.\n\n"
            "La raya blanca de cada nivel marca el acierto que esperaba el modelo. "
            + ("Los que caen justo en la línea no cuentan como acierto ni como fallo." if kind == "Partidos" else
               "Los props se califican contra una línea de referencia (la mediana de los últimos 8 partidos del jugador), "
               "no contra la línea de una casa, y por eso no muestran ganancia. No se cuentan los \"no anota TD\", "
               "que aciertan casi siempre y nadie juega."))


# ------------------------------------------------------------------ PROPS
def page_props():
    proj, models = props_or_warn()
    st.markdown('<div class="h">Props de jugadores</div>', unsafe_allow_html=True)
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


# ------------------------------------------------------------------ MÁS
def tool_table():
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


def tool_weather():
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


def tool_model():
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


def tool_data():
    st.write("Baja solo la temporada actual (~20 MB, menos de un minuto), reconstruye los datos y rehace el backtest de partidos.")
    full = st.checkbox("Descarga completa (todas las temporadas, ~400 MB)", value=False)
    if st.button("Actualizar ahora"):
        from nflapp.cli import update
        with st.status("Actualizando...", expanded=True) as s:
            update(full=full, log=st.write)
            s.update(label="Listo", state="complete")
        st.cache_data.clear(); st.cache_resource.clear()
        st.rerun()


def page_more():
    tools = {"Tabla": tool_table, "Clima": tool_weather, "Modelo": tool_model, "Datos": tool_data}
    sel = st.segmented_control("Herramienta", list(tools), default="Tabla", label_visibility="collapsed")
    if sel:
        tools[sel]()


page, game = st.session_state.page, st.session_state.game
if page == "Partido" and game in set(week_games.game_id):
    page_game(game)
else:
    {"Historial": page_history, "Props": page_props, "Más": page_more}.get(page, page_home)()
