"""Nombre corto y colores de cada equipo (nflverse teams_colors_logos.csv).

Los logos estan en static/logos/<SIGLAS>.png y los sirve la propia app
(enableStaticServing en .streamlit/config.toml), sin depender de otro sitio.
"""
TEAMS = {
    "ARI": ("Cardinals", "#97233F"), "ATL": ("Falcons", "#A71930"), "BAL": ("Ravens", "#241773"),
    "BUF": ("Bills", "#00338D"), "CAR": ("Panthers", "#0085CA"), "CHI": ("Bears", "#E64100"),
    "CIN": ("Bengals", "#FB4F14"), "CLE": ("Browns", "#FF3C00"), "DAL": ("Cowboys", "#2B5C9E"),
    "DEN": ("Broncos", "#FB4F14"), "DET": ("Lions", "#0076B6"), "GB": ("Packers", "#2F6B50"),
    "HOU": ("Texans", "#A71930"), "IND": ("Colts", "#1F5FA8"), "JAX": ("Jaguars", "#006778"),
    "KC": ("Chiefs", "#E31837"), "LA": ("Rams", "#003594"), "LAC": ("Chargers", "#007BC7"),
    "LV": ("Raiders", "#8A9096"), "MIA": ("Dolphins", "#008E97"), "MIN": ("Vikings", "#4F2683"),
    "NE": ("Patriots", "#C60C30"), "NO": ("Saints", "#D3BC8D"), "NYG": ("Giants", "#2448A0"),
    "NYJ": ("Jets", "#12724F"), "PHI": ("Eagles", "#00707A"), "PIT": ("Steelers", "#FFB612"),
    "SEA": ("Seahawks", "#69BE28"), "SF": ("49ers", "#AA0000"), "TB": ("Buccaneers", "#A71930"),
    "TEN": ("Titans", "#4495D2"), "WAS": ("Commanders", "#8A2525"),
}


def color(team: str) -> str:
    return TEAMS.get(team, ("", "#6b7280"))[1]


def nick(team: str) -> str:
    return TEAMS.get(team, (team, ""))[0]


def logo(team: str, cls: str = "lg") -> str:
    return f'<img class="{cls}" src="app/static/logos/{team}.png" alt="" loading="lazy">'
