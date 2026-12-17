"""Coordenadas de estadios por stadium_id de nflverse.

Por que existe: el clima se consulta por latitud/longitud. nflverse identifica el
estadio con `stadium_id` (p.ej. 'GNB00' = Lambeau), pero no trae coordenadas.
`azimuth` es la orientacion del campo (grados, eje de las porterias) y sirve para
descomponer el viento en componente a lo largo del campo (afecta patadas y pases
profundos) frente a componente cruzada. Cuando no se conoce, se deja en NaN y se
usa la velocidad total del viento.

`roof` aqui es el techo *por defecto* del estadio; el de cada partido viene en
games.csv (un techo retractil puede abrirse o cerrarse ese dia).
"""
import pandas as pd

# stadium_id, nombre, lat, lon, roof por defecto, azimuth
_ROWS = [
    ("ATL00", "Georgia Dome", 33.7580, -84.4010, "dome", 90.0),
    ("ATL97", "Mercedes-Benz Stadium", 33.7554, -84.4008, "retractable", 70.9),
    ("BAL00", "M&T Bank Stadium", 39.2780, -76.6227, "outdoors", 289.5),
    ("BOS00", "Gillette Stadium", 42.0909, -71.2643, "outdoors", 343.0),
    ("BUF00", "Highmark Stadium", 42.7738, -78.7870, "outdoors", 302.1),
    ("BUF01", "Rogers Centre", 43.6414, -79.3892, "dome", 346.4),
    ("CAR00", "Bank of America Stadium", 35.2258, -80.8528, "outdoors", 322.4),
    ("CHI98", "Soldier Field", 41.8623, -87.6167, "outdoors", 353.9),
    ("CIN00", "Paycor Stadium", 39.0950, -84.5160, "outdoors", 320.6),
    ("CLE00", "Huntington Bank Field", 41.5061, -81.6995, "outdoors", 56.1),
    ("DAL00", "AT&T Stadium", 32.7478, -97.0928, "retractable", 68.0),
    ("DEN00", "Empower Field at Mile High", 39.7439, -105.0201, "outdoors", 0.0),
    ("DET00", "Ford Field", 42.3400, -83.0456, "dome", 63.7),
    ("FRA00", "Deutsche Bank Park", 50.0686, 8.6455, "outdoors", float("nan")),
    ("GER00", "Allianz Arena", 48.2188, 11.6247, "outdoors", float("nan")),
    ("MUN01", "Allianz Arena", 48.2188, 11.6247, "outdoors", float("nan")),
    ("GNB00", "Lambeau Field", 44.5013, -88.0622, "outdoors", 0.0),
    ("HOU00", "NRG Stadium", 29.6847, -95.4108, "retractable", 358.2),
    ("IND00", "Lucas Oil Stadium", 39.7601, -86.1638, "retractable", 26.6),
    ("JAX00", "EverBank Stadium", 30.3239, -81.6373, "outdoors", 16.7),
    ("KAN00", "GEHA Field at Arrowhead Stadium", 39.0489, -94.4839, "outdoors", 316.3),
    ("LAX01", "SoFi Stadium", 33.9535, -118.3392, "dome", 338.2),
    ("LAX97", "Dignity Health Sports Park", 33.8640, -118.2610, "outdoors", float("nan")),
    ("LAX99", "Los Angeles Memorial Coliseum", 34.0142, -118.2878, "outdoors", 90.0),
    ("LON00", "Wembley Stadium", 51.5558, -0.2797, "outdoors", 90.0),
    ("LON01", "Twickenham Stadium", 51.4561, -0.3417, "outdoors", 324.8),
    ("LON02", "Tottenham Hotspur Stadium", 51.6044, -0.0664, "outdoors", float("nan")),
    ("MAD01", "Santiago Bernabeu", 40.4531, -3.6883, "retractable", float("nan")),
    ("MEL00", "Melbourne Cricket Ground", -37.8200, 144.9834, "outdoors", float("nan")),
    ("MEX00", "Estadio Azteca", 19.3029, -99.1504, "outdoors", 5.9),
    ("MIA00", "Hard Rock Stadium", 25.9581, -80.2389, "outdoors", 302.1),
    ("MIN00", "Mall of America Field (Metrodome)", 44.9739, -93.2581, "dome", float("nan")),
    ("MIN01", "U.S. Bank Stadium", 44.9739, -93.2581, "dome", 309.9),
    ("MIN98", "TCF Bank Stadium", 44.9760, -93.2250, "outdoors", 90.0),
    ("NAS00", "Nissan Stadium", 36.1664, -86.7714, "outdoors", 334.6),
    ("NOR00", "Caesars Superdome", 29.9511, -90.0812, "dome", 30.0),
    ("NYC01", "MetLife Stadium", 40.8135, -74.0744, "outdoors", 345.5),
    ("OAK00", "Oakland Coliseum", 37.7517, -122.2006, "outdoors", 324.7),
    ("PAR00", "Stade de France", 48.9245, 2.3602, "outdoors", float("nan")),
    ("PHI00", "Lincoln Financial Field", 39.9008, -75.1675, "outdoors", 351.0),
    ("PHO00", "State Farm Stadium", 33.5276, -112.2626, "retractable", 330.0),
    ("PIT00", "Acrisure Stadium", 40.4468, -80.0158, "outdoors", 333.9),
    ("RIO00", "Maracana", -22.9122, -43.2302, "outdoors", float("nan")),
    ("SAO00", "Arena Corinthians", -23.5453, -46.4742, "outdoors", float("nan")),
    ("SDG00", "Qualcomm Stadium", 32.7831, -117.1194, "outdoors", 291.6),
    ("SEA00", "Lumen Field", 47.5952, -122.3316, "outdoors", 0.0),
    ("SFO00", "Candlestick Park", 37.7136, -122.3861, "outdoors", 0.0),
    ("SFO01", "Levi's Stadium", 37.4030, -121.9700, "outdoors", 330.0),
    ("STL00", "Edward Jones Dome", 38.6328, -90.1886, "dome", 15.0),
    ("TAM00", "Raymond James Stadium", 27.9758, -82.5033, "outdoors", 0.0),
    ("VEG00", "Allegiant Stadium", 36.0908, -115.1837, "dome", 0.0),
    ("WAS00", "Northwest Stadium", 38.9078, -76.8644, "outdoors", 295.0),
]

STADIUMS = pd.DataFrame(_ROWS, columns=["stadium_id", "stadium_name", "lat", "lon", "default_roof", "azimuth"])


def stadium_table() -> pd.DataFrame:
    return STADIUMS.copy()
