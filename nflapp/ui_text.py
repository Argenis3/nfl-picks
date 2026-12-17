"""Traduce los numeros del modelo a frases cortas para la vista por partido.

Regla: cada mercado termina en UNA frase con el pick (o "sin ventaja"), cuanto
gana en promedio (EV) y un nivel de confianza. Los numeros finos quedan en la
tabla detallada para quien los quiera.
"""
import numpy as np

TEAM_ES = {}  # se usan las siglas tal cual (BUF, GB...)

DAYS = {"Mon": "Lun", "Tue": "Mar", "Wed": "Mié", "Thu": "Jue", "Fri": "Vie", "Sat": "Sáb", "Sun": "Dom"}


def confidence(ev: float) -> str:
    """Nivel por EV. Los cortes son conservadores: un 3% de EV ya es bueno en la NFL."""
    if not np.isfinite(ev) or ev < 0.02:
        return "sin ventaja"
    if ev < 0.05:
        return "baja"
    if ev < 0.09:
        return "media"
    return "alta"


def pct(x: float) -> str:
    return f"{100 * x:.0f}%" if np.isfinite(x) else "—"


def fmt_line(x: float) -> str:
    return f"{x:+.1f}".replace("+0.0", "PK")


def spread_verdict(r: dict, min_ev: float) -> dict:
    sl = r.get("spread_line", np.nan)
    if not np.isfinite(sl):
        return {"title": "Sin línea", "detail": "", "ev": np.nan, "pick": None}
    home, away = r["home_team"], r["away_team"]
    fav = home if sl > 0 else away
    market = f"{fav} {-abs(sl):.1f}" if sl != 0 else f"{home} PK"
    opts = [(r.get("ev_home_spread", np.nan), f"{home} {fmt_line(-sl)}", r.get("p_home_cover", np.nan)),
            (r.get("ev_away_spread", np.nan), f"{away} {fmt_line(sl)}", r.get("p_away_cover", np.nan))]
    ev, pick, p = max(opts, key=lambda o: o[0] if np.isfinite(o[0]) else -9)
    model = r["model_margin"]
    lean = f"Nuestro modelo ve a {home if model > 0 else away} por {abs(model):.1f}."
    if ev >= min_ev:
        return {"title": f"{pick}", "detail": f"Gana {pct(p)} de las veces · EV {100*ev:+.1f}% · confianza {confidence(ev)}",
                "ev": ev, "pick": pick, "market": market, "note": lean}
    return {"title": "Sin ventaja", "detail": f"Línea {market}. {lean} En spreads el mercado casi siempre tiene razón.",
            "ev": ev, "pick": None, "market": market}


def total_verdict(r: dict, min_ev: float) -> dict:
    tl = r.get("total_line", np.nan)
    if not np.isfinite(tl):
        return {"title": "Sin línea", "detail": "", "ev": np.nan, "pick": None}
    eo, eu = r.get("ev_over", np.nan), r.get("ev_under", np.nan)
    adj = r.get("weather_adj_total", 0.0)
    why = (f"El clima baja el total {abs(adj):.1f} pts más de lo que ya descontó la línea."
           if adj <= -0.5 else "El clima no mueve este total.")
    if np.nan_to_num(eu, nan=-9) >= np.nan_to_num(eo, nan=-9):
        ev, pick, p = eu, f"Under {tl}", r.get("p_under", np.nan)
    else:
        ev, pick, p = eo, f"Over {tl}", r.get("p_over", np.nan)
    if ev >= min_ev:
        return {"title": pick, "detail": f"Total justo {r['fair_total']:.1f} · gana {pct(p)} · EV {100*ev:+.1f}% · confianza {confidence(ev)}",
                "ev": ev, "pick": pick, "note": why}
    return {"title": "Sin ventaja", "detail": f"Línea {tl}, total justo {r['fair_total']:.1f}. {why}", "ev": ev, "pick": None}


def ml_verdict(r: dict, min_ev: float) -> dict:
    home, away = r["home_team"], r["away_team"]
    ph = r["p_home_win"]
    fav, pf = (home, ph) if ph >= 0.5 else (away, 1 - ph)
    base = f"{fav} gana {pct(pf)}"
    mk = r.get("market_p_home", np.nan)
    if np.isfinite(mk):
        base += f" (mercado: {pct(mk if fav == home else 1 - mk)})"
    eh, ea = r.get("ev_home_ml", np.nan), r.get("ev_away_ml", np.nan)
    ev, pick = max([(eh, f"{home} ML"), (ea, f"{away} ML")], key=lambda o: o[0] if np.isfinite(o[0]) else -9)
    if np.isfinite(ev) and ev >= min_ev:
        return {"title": pick, "detail": f"{base} · EV {100*ev:+.1f}% · confianza {confidence(ev)}", "ev": ev, "pick": pick}
    return {"title": "Sin ventaja", "detail": base, "ev": ev, "pick": None}


def weather_sentence(r: dict) -> str:
    if r.get("indoor", 0) == 1:
        return "Techado: el clima no cuenta."
    if str(r.get("source", "")) != "open-meteo":
        return "No hay pronóstico disponible (sin internet o el partido está a más de 16 días). Se asume clima neutro."
    parts = [f"{r['temp_f']:.0f}°F ({(r['temp_f'] - 32) / 1.8:.0f}°C)", f"viento {r['wind_mph']:.0f} mph"]
    wet = r.get("wet", 0)
    kind = "nieve" if r.get("snow", 0) >= 0.5 * wet and wet > 0 else "lluvia"
    if wet >= 0.6:
        parts.append(f"{kind} probable ({pct(wet)})")
    elif wet >= 0.2:
        parts.append(f"posible {kind} ({pct(wet)})")
    else:
        parts.append("seco")
    alerts = []
    if r["wind_mph"] >= 15:
        alerts.append("viento fuerte: castiga pases largos y patadas")
    if wet >= 0.4:
        alerts.append("balón mojado: menos yardas por aire")
    if r["temp_f"] < 32:
        alerts.append("bajo cero")
    return ", ".join(parts) + (". " + "; ".join(alerts).capitalize() + "." if alerts else ".")


MARKET_ES = {"passing_yards": "Yardas de pase", "completions": "Pases completos", "passing_tds": "TD de pase",
             "rushing_yards": "Yardas por tierra", "receiving_yards": "Yardas de recepción",
             "receptions": "Recepciones", "rush_rec_yards": "Yardas tierra + recepción", "anytime_td": "Anota TD",
             "kicking_points": "Puntos del pateador", "fg_made": "Goles de campo"}


# ------------------------------------------------------------- tarjetas HTML
# Estilo inspirado en la tarjeta de referencia: fondo oscuro, porcentaje grande,
# barra de probabilidad y etiqueta de confianza. HTML propio porque los widgets
# nativos de Streamlit no permiten este layout compacto.
CSS = """
<style>
.pk-card{background:#0f1623;border:1px solid #2a3344;border-radius:12px;padding:14px 16px;margin:6px 0 14px 0;
 color:#e6e9ef;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.pk-top{display:flex;justify-content:space-between;align-items:center;font-size:13px;color:#aab3c2}
.pk-tags span{margin-left:6px;padding:2px 8px;border-radius:10px;font-size:12px;background:#1e2633;border:1px solid #2a3344}
.pk-tag-warn{color:#f5b041} .pk-tag-done{color:#aab3c2}
.pk-game{font-weight:700;font-size:16px;margin:6px 0 8px 0}
.pk-row{margin:8px 0}
.pk-head{display:flex;justify-content:space-between;align-items:baseline}
.pk-pick{font-size:18px;font-weight:700} .pk-pick small{font-size:12px;color:#aab3c2;font-weight:400;margin-left:4px}
.pk-pct{font-size:20px;font-weight:700}
.pk-conf{font-size:11px;padding:2px 7px;border-radius:8px;margin-left:6px;vertical-align:middle}
.pk-alta{background:#12352a;color:#4ade80} .pk-media{background:#3a3012;color:#facc15} .pk-baja{background:#2b2f37;color:#aab3c2}
.pk-bar{height:9px;background:#1e2633;border-radius:6px;overflow:hidden;margin-top:5px}
.pk-bar div{height:100%;background:#5b8def;border-radius:6px}
.pk-sub{font-size:12px;color:#8b95a7;margin-top:3px}
.pk-sug{font-size:13px;color:#c9d1dd;margin-top:10px} .pk-sug b{color:#fff}
.pk-alert{font-size:13px;color:#f5b041;margin-top:4px}
.pk-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px}
.pk-mini{background:#0f1623;border:1px solid #2a3344;border-radius:10px;padding:10px 12px;color:#e6e9ef;
 font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.pk-mini .pk-name{font-weight:700;font-size:14px} .pk-mini .pk-mk{font-size:12px;color:#aab3c2}
.pk-line{display:flex;justify-content:space-between;font-size:13px;margin-top:6px}
@media (max-width:640px){
 .pk-card{padding:12px 12px;border-radius:10px}
 .pk-pick{font-size:16px} .pk-pct{font-size:18px} .pk-game{font-size:17px}
 .pk-head{gap:6px} .pk-pick small{display:block;margin-left:0}
}
</style>
"""


def conf_label(p: float) -> tuple[str, str]:
    """Confianza segun la probabilidad del lado mostrado."""
    if p >= 0.65:
        return "Alta", "pk-alta"
    if p >= 0.55:
        return "Media", "pk-media"
    return "Baja", "pk-baja"


def prob_row(pick: str, sub: str, p: float, note: str = "") -> str:
    lab, cls = conf_label(p)
    return (f'<div class="pk-row"><div class="pk-head"><div class="pk-pick">{pick}<small>{sub}</small></div>'
            f'<div><span class="pk-pct">{100 * p:.1f}%</span><span class="pk-conf {cls}">{lab}</span></div></div>'
            f'<div class="pk-bar"><div style="width:{100 * min(max(p, 0), 1):.1f}%"></div></div>'
            + (f'<div class="pk-sub">{note}</div>' if note else "") + "</div>")


def best_market(r: dict, min_ev: float):
    """El lado con mayor EV entre spread, total y ML, con su cuota decimal."""
    from .odds import american_to_decimal
    home, away, sl, tl = r["home_team"], r["away_team"], r.get("spread_line", np.nan), r.get("total_line", np.nan)

    def dec(a):
        return american_to_decimal(a) if a is not None and np.isfinite(a) else 1.909
    c = []
    if np.isfinite(sl):
        c += [(r.get("ev_home_spread", np.nan), f"{home} {fmt_line(-sl)} (spread)", dec(r.get("home_spread_odds"))),
              (r.get("ev_away_spread", np.nan), f"{away} {fmt_line(sl)} (spread)", dec(r.get("away_spread_odds")))]
    if np.isfinite(tl):
        c += [(r.get("ev_over", np.nan), f"Over {tl}", dec(r.get("over_odds"))),
              (r.get("ev_under", np.nan), f"Under {tl}", dec(r.get("under_odds")))]
    c += [(r.get("ev_home_ml", np.nan), f"{home} (moneyline)", dec(r.get("home_moneyline"))),
          (r.get("ev_away_ml", np.nan), f"{away} (moneyline)", dec(r.get("away_moneyline")))]
    c = [x for x in c if np.isfinite(x[0])]
    if not c:
        return None
    ev, label, d = max(c)
    return (ev, label, d) if ev >= min_ev else None


def game_card(r: dict, when: str, started: bool, alerts: list[str], min_ev: float) -> str:
    home, away = r["home_team"], r["away_team"]
    tags = []
    if started:
        tags.append('<span class="pk-tag-done">Ya empezó</span>')
    if alerts:
        tags.append('<span class="pk-tag-warn">Con cuidado</span>')
    ph = r["p_home_win"]
    win, pw = (home, ph) if ph >= 0.5 else (away, 1 - ph)
    mk = r.get("market_p_home", np.nan)
    rows = [prob_row(win, "gana", pw, f"Mercado: {100 * (mk if win == home else 1 - mk):.1f}%" if np.isfinite(mk) else "")]
    sl = r.get("spread_line", np.nan)
    if np.isfinite(sl) and np.isfinite(r.get("p_home_cover", np.nan)):
        ph_c, pa_c = r["p_home_cover"], r["p_away_cover"]
        team, line, p = (home, -sl, ph_c) if ph_c >= pa_c else (away, sl, pa_c)
        push = r.get("p_spread_push", 0)
        rows.append(prob_row(f"{team} {fmt_line(line)}", "cubre el spread", p,
                             f"Empate con la línea (push): {100 * push:.1f}%" if push > 0.005 else ""))
    tl = r.get("total_line", np.nan)
    if np.isfinite(tl) and np.isfinite(r.get("p_over", np.nan)):
        side, p = ("Over", r["p_over"]) if r["p_over"] >= r["p_under"] else ("Under", r["p_under"])
        adj = r.get("weather_adj_total", 0.0)
        note = f"Total justo {r['fair_total']:.1f}" + (f" · el clima resta {abs(adj):.1f} pts" if adj <= -0.5 else "")
        rows.append(prob_row(f"{side} {tl}", "puntos totales", p, note))
    bm = best_market(r, min_ev)
    sug = (f'Mercado sugerido: <b>{bm[1]}</b> @ {bm[2]:.2f} · EV {100 * bm[0]:+.1f}%' if bm
           else "Mercado sugerido: <b>ninguno</b> · sin ventaja frente a las cuotas")
    al = "".join(f'<div class="pk-alert">! {a}</div>' for a in alerts)
    return (f'<div class="pk-card"><div class="pk-top"><span>{when}</span><span class="pk-tags">{"".join(tags)}</span></div>'
            f'<div class="pk-game">{away} @ {home}</div>{"".join(rows)}<div class="pk-sug">{sug}</div>{al}</div>')


# Escalones tipicos de lineas alternativas por mercado
LADDERS = {
    "passing_yards": [175, 200, 225, 250, 275, 300, 325],
    "completions": [15, 18, 20, 22, 25, 28],
    "passing_tds": [1, 2, 3],
    "rushing_yards": [25, 40, 50, 60, 75, 90, 100, 125],
    "receiving_yards": [25, 40, 50, 60, 75, 90, 100, 125],
    "receptions": [2, 3, 4, 5, 6, 7, 8],
    "rush_rec_yards": [40, 50, 60, 75, 90, 100, 125],
    "kicking_points": [4, 5, 6, 7, 8, 9, 10, 12],
    "fg_made": [1, 2, 3, 4],
}


def ladder_points(market: str, proj: float, n: int = 3) -> list:
    """Los n escalones mas cercanos a la proyeccion (uno por debajo, cerca y por encima)."""
    L = LADDERS[market]
    return sorted(sorted(L, key=lambda x: abs(x - proj))[:n])


def prop_card(name: str, team: str, market_es: str, proj_txt: str, lines: list[tuple[str, float]],
              extra: str = "") -> str:
    body = ""
    for label, p in lines:
        lab, cls = conf_label(p)
        body += (f'<div class="pk-line"><span>{label}</span><span><b>{100 * p:.0f}%</b>'
                 f'<span class="pk-conf {cls}">{lab}</span></span></div>'
                 f'<div class="pk-bar"><div style="width:{100 * p:.0f}%"></div></div>')
    return (f'<div class="pk-mini"><div class="pk-name">{name} <span class="pk-mk">{team}</span></div>'
            f'<div class="pk-mk">{market_es} · proyección {proj_txt}</div>{body}'
            + (f'<div class="pk-sub">{extra}</div>' if extra else "") + "</div>")
