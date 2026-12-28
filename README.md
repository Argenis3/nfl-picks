# NFL Picks — líneas y props con clima (V5)

Evolución de tu `Modelo_NFL_Arge` (V1–V4). Conserva las ideas buenas (ridge con
encogimiento, vida media temporal, cortes sin fuga de información, emparejamiento
exacto de nombres en The Odds API) y agrega lo que faltaba: modelo de totales,
clima pronosticado con lluvia en el centro, números clave, anclaje al mercado y un
modelo de props distribucional.

## Arranque rápido (Windows)

1. Doble clic en `INSTALAR.bat` (crea `.venv` e instala dependencias).
2. Doble clic en `ABRIR_APP.bat`. Se abre en el navegador.
3. Cada semana: **Más > Datos** (o `ACTUALIZAR.bat`).

El ZIP trae los datos ya procesados y el backtest hecho, así que la app abre sin
descargar nada. Cada actualización baja solo la temporada en curso (~20 MB): las temporadas
pasadas vienen resumidas en `data/cache`. Para precios en vivo pega tu clave de The Odds API en la
ventana de Ajustes (o define `ODDS_API_KEY`); sin clave, la app usa las líneas de
consenso de nflverse.

Línea de comandos: `python -m nflapp.cli update | backtest | week`.
Pruebas: `python -m pytest tests`.

## Cómo está organizada

* **Inicio**: la jornada en tarjetas (logos, hora y el pick más probable). Toca una para ver el
  partido completo: picks, clima, alertas, cómo han salido los picks parecidos y los props.
* **Historial**: aciertos y fallos por nivel de probabilidad (Alta 65%+, Media 55-65%, Baja menos
  de 55%), con filtros por temporada, mercado y resultado, para partidos y props.
* **Props** y **Más** (tabla completa, clima, modelo y datos). Los ajustes están arriba a la derecha.

### De dónde sale el historial (`nflapp/history.py`)

`python -m nflapp.cli update` (lo que corre la Action) guarda en `results/history/` los picks de
los próximos 7 días **antes** de que se jueguen, con la línea y el pronóstico de ese momento. Un pick
de un partido que ya empezó no se vuelve a escribir. Para los partidos anteriores a ese registro se
usan picks reconstruidos con el backtest walk-forward, y la app dice cuántos hay de cada tipo.

## Usarla desde el celular

La app detecta el celular por el navegador y cambia sola a la **vista móvil**: la
jornada queda arriba, los ajustes en un botón, los props salen como
tarjetas (un mercado a la vez) y las tablas muestran solo las columnas que caben. En
cualquier momento puedes cambiar de vista con el interruptor *Vista móvil* en Ajustes,
o forzarla con `?vista=movil` / `?vista=pc` al final de la URL.

Para abrirla en el celular con la app corriendo en tu PC:

1. Abre la app en la PC con `ABRIR_APP.bat`.
2. En la ventana de Ajustes, busca **Abrir en el celular** y escanea el QR (o escribe la
   dirección `http://192.168.x.x:8501` que aparece ahí).
3. El celular tiene que estar en el mismo Wi-Fi. La primera vez Windows pregunta si
   permites Python en la red: acepta para redes privadas. Si ya lo negaste, ve a
   Firewall de Windows > Permitir una aplicación y marca Python en "Privada".

Tip: en el navegador del celular usa "Agregar a pantalla de inicio" para tenerla como
un ícono más.

Si ya tenías la app instalada, corre otra vez `INSTALAR.bat`: la vista móvil necesita
Streamlit 1.46 o más nuevo y la librería `segno` para el QR.

## En la nube (Streamlit Community Cloud)

Este repo está listo para Streamlit Cloud: `app.py` como archivo principal, Python 3.12.
La clave de The Odds API va en *Settings > Secrets* de la app como
`ODDS_API_KEY = "tu_clave"`. En la nube el pronóstico de Open-Meteo funciona igual.

Los datos se actualizan solos con GitHub Actions (`.github/workflows/actualizar-datos.yml`):
martes, jueves y sábado. Para forzarlo: pestaña Actions > Actualizar datos > Run workflow.
Cada actualización hace un commit con los datos nuevos y Streamlit reinicia la app.
El botón de Más > Datos también funciona en la nube, pero lo que baje se pierde
cuando la app se reinicia; la tarea automática es la que deja los datos guardados.

## Cómo leer la app

En **Inicio**, cada tarjeta trae el pick más probable del partido y su nivel. Al abrirla ves:

- los tres picks (ganador, spread y total) con su probabilidad y el mercado sugerido, si alguno
  supera el EV mínimo de Ajustes;
- alertas de QB, viento, lluvia y nieve, y el clima en una frase;
- los picks parecidos de la temporada: cuántos acertaron en ese mercado y nivel;
- las proyecciones de props de los jugadores clave.

Las tablas con todos los números siguen en **Más > Tabla** y en **Props**.

## Disponibilidad de jugadores y props

Quién juega sale de `availability.py`, que combina el roster semanal de nflverse (IR,
cortados, practice squad), el reporte de lesiones (Out 0%, Doubtful 25%, Questionable 75%;
si el de la semana aún no sale se usa el de la anterior) y la actividad reciente (no
apareció en los 2 últimos partidos de su equipo). Los que juegan menos de 35% se ocultan.

**QB titular.** Se usa el titular anunciado (nflverse lo publica en `games.csv`), salvo que
el reporte de esta semana lo descarte o esté en reserva. Si casi no tiene historial, hereda
el volumen de pase reciente de su equipo con el descuento medido en 771 casos de 2012–2026:
yardas ×0.87, completos ×0.89, TD ×0.78.

**Bajas.** El volumen de los ausentes ya no se reparte con un porcentaje inventado: entra
como variable del modelo y su efecto se estima. Con 30% de los targets fuera, los demás
suben alrededor de 7%; con 30% de los acarreos fuera, los otros corredores suben ~13%. La
versión anterior repartía 80% e inflaba a los que se quedaban.

La tabla de props muestra proyección, mediana, promedio de 12, últimos 3, inclinación
Over/Under (contra la línea real si hay clave de Odds API; si no, contra el promedio de 12)
y los ajustes que explican la proyección: bajas, tendencia, clima y probabilidad de jugar.
El botón Analizar abre el detalle con historial, rango y calculadora de EV para una línea.

## Estructura

```
nflapp/
  data/
    sources.py      descargas (nflverse, WeatherData)
    stadiums.py     coordenadas y orientación de cada estadio
    weather.py      clima histórico + pronóstico Open-Meteo -> variables canónicas
    schedule.py     calendario y kickoff en UTC
    build.py        datasets procesados (partido, equipo-partido, jugador-partido)
  models/
    weather_effects.py  efecto físico del clima en puntos
    game_model.py       ratings ataque/defensa (ridge + EPA + clima)
    distributions.py    margen/total discretos con números clave
    market_model.py     línea justa = mercado + ajustes (lo que el mercado no descuenta)
    qb.py               valor del QB titular contra el que venía jugando
    props_model.py      props: media log-lineal + distribución
  predict.py        pipeline de la jornada
  odds.py           cuotas, vig, EV, Kelly, cliente The Odds API
  backtest.py / props_backtest.py
app.py              interfaz Streamlit
```

## Datos

| Fuente | Qué aporta |
|---|---|
| nflverse/nfldata `games.csv` | calendario, marcadores, líneas de cierre (spread, total, ML con sus cuotas), techo, temp, viento |
| nflverse-data play-by-play | EPA por jugada para cada equipo (2012–hoy) |
| nflverse-data stats_player_week | estadísticas por jugador y partido para props |
| nflverse-data injuries | reportes de lesiones (Out se excluye de props) |
| ThompsonJamesBliss/WeatherData | clima horario Meteostat por partido 2000–2020 (precipitación numérica) |
| Open-Meteo | pronóstico horario por estadio, gratis y sin clave |
| The Odds API (opcional) | precios en vivo de varias casas, líneas y props |

**Viento y temperatura.** `games.csv` trae esas columnas vacías en muchos partidos recientes
(72% de los de 2026 al aire libre, 46% de 2022). Se completan con el texto del play-by-play
("Temp: 41° F, Wind: NW 18 mph"); antes se rellenaban con 60 °F y 6 mph.

**Lluvia histórica.** Hasta 2020 hay precipitación horaria numérica en la ventana del
partido. Desde 2021 solo existe el texto de nflverse, que subregistra la lluvia ligera.
Se probó taparlo con la precipitación horaria de ERA5 (2012–2026) y los totales no
mejoraron (error medio 10.376 contra 10.374), así que no se usa.

**Variables canónicas de clima** (iguales para histórico y pronóstico):
`indoor`, `temp_f`, `wind_mph`, `precip_in` (pulgadas/h), `rain_level` (0–3 con
umbrales NWS), `snow`, `wet`. En el pronóstico `wet` = probabilidad máxima horaria
de precipitación durante el partido, y `rain_level` = probabilidad × intensidad si
llueve. Un 40% de lluvia no se trata como lluvia segura. Las probabilidades
horarias no se tratan como independientes (son el mismo frente).

## Modelo de partido

1. **Efecto físico del clima** (`weather_effects.py`). Regresión de los puntos de
   cada equipo sobre clima + efectos fijos ataque/defensa por equipo-temporada
   (ridge). Los efectos fijos evitan confundir "Buffalo juega con nieve" con "la
   nieve sube los puntos". Estimado con 12 temporadas, sin decaimiento.
   Resultado actual (puntos del **total**): balón mojado −2.7, lluvia moderada o
   fuerte −2.9 adicional, viento −0.39 por mph por encima de 10, frío −0.19 por °F
   por debajo de 40.
2. **Ratings** (`game_model.py`). `pts = mu + localía + Ataque[eq] + Defensa[rival] + clima`,
   ridge ponderado con vida media de 0.4 años. El objetivo mezcla 50% puntos y 50%
   puntos implícitos por EPA (22.4 + 0.73·EPA) para quitar ruido de suerte.
   Hiperparámetros elegidos en 2016–2020, igual que hacía tu `improve.py`.
3. **Números clave** (`distributions.py`). Normal discretizada y reponderada por la
   frecuencia real de cada margen (el 3 pesa ×2.7, el 7 ×1.7). El centro se ajusta
   para que la línea justa sea 50/50. Comprar medio punto alrededor del 3 vale ~4
   puntos de probabilidad.
4. **QB titular** (`qb.py`). El rating trae adentro al QB que jugó los partidos recientes. Si
   hoy juega otro, se suma la diferencia de valor (EPA por jugada, encogido hacia un QB de
   reemplazo). Baja el error del margen de 10.16 a 10.08 en 2018–2026.
5. **Cuotas disparejas.** Un −3 a −130/+110 no es una línea de −3. La línea justa del mercado
   se saca de las cuotas sin vig; antes esos +3 a +110 salían como picks
   falsos (117 en 2018–2026, ROI −9%).
6. **Anclaje al mercado** (`market_model.py`). Ver resultados abajo.

## Resultados del backtest (walk-forward, sin fuga)

**Spread.** El modelo de ratings no le gana a la línea de cierre (MAE 10.1 contra
9.8 del mercado). El peso óptimo del modelo sobre el mercado es λ ≈ 0–0.1. Lo digo
directo: con datos públicos no hay ventaja sistemática en spreads. Ahí el valor
está en comparar precios entre casas (Más > Tabla con clave de Odds API) y en
los números clave.

**Totales con clima.** El mercado sí baja el total con viento y lluvia, pero se
queda corto. Ajustando la línea de cierre con los coeficientes de clima estimados
solo con temporadas anteriores (2018–2026):

| umbral (pts vs línea) | apuestas | acierto | ROI a −110 |
|---|---|---|---|
| ≥ 0.5 | 445 | 58.9% | +12.4% |
| ≥ 1.0 | 300 | 60.0% | +14.5% |
| ≥ 2.0 | 125 | 61.6% | +17.6% |

**Advertencia importante:** esto usa el clima **observado**. Al apostar solo tienes
el pronóstico, y la lluvia se pronostica peor que el viento. La ventaja real va a
ser menor. Lo honesto es tomar esta tabla como techo, no como expectativa.

**Moneyline.** La conversión spread→probabilidad usa una normal con σ ≈ 11.2
estimada por máxima verosimilitud (los favoritos de 14+ ganan ~91%).

## Props

`E[Y] = base × exp(nivel + entorno + rival + bajas + clima)`

- `base`: EWMA de los últimos partidos (vida media de 4) encogida hacia la media de su
  posición (empirical Bayes).
- `nivel`: corrige la base con memoria larga (vida media de 16 partidos) y con el volumen
  (targets, acarreos, intentos, yardas aéreas), que es más estable que las yardas.
- `entorno`: puntos implícitos del equipo y spread. `rival`: lo que permite a la posición.
- `bajas`: volumen de los compañeros ausentes y cambio de QB.
- `clima`: un vector por mercado, encogido hacia 0. Antes salía +19% de yardas de carrera con
  nieve por un puñado de partidos; ahora queda cerca de +5%.
- Se estima con regresión Poisson y penalización ridge.
- Distribución: binomial negativa para recepciones, TD y goles de campo; empírica de Y/μ por
  tramos para yardas, completos y puntos de pateador. La probabilidad de anotar un TD se
  recalibra con una logística.

**Backtest contra la versión anterior** (mismas 90 mil líneas proxy: mediana de los últimos 8
a x.5). La versión se eligió con 2019–2022 y se comprobó en 2023–2026: mejora el Brier en los
10 mercados en los dos periodos. La mejora es pequeña pero consistente (−0.0018 en promedio,
IC 95% de −0.0022 a −0.0015). Las más grandes en 2023–2026: goles de campo 0.2247 → 0.2203,
completos 0.2373 → 0.2340, TD 0.1932 → 0.1905.

En partidos mojados o con viento ≥15 mph, el clima baja el Brier de yardas de pase de 0.243 a
0.227. Calibración buena entre 10% y 90%; por debajo de 10% sigue algo pesimista (dice 8%,
pasa 12%; antes 17%).

## Limitaciones que conviene tener presentes

- Lesiones: el rating de equipo solo se ajusta por el QB, no por línea ofensiva, receptores
  o defensa.
- En el backtest de props, "ausente" es quien no aparece en las estadísticas de ese partido.
  Antes del kickoff solo tienes el reporte de lesiones, que es menos seguro.
- Las líneas de nflverse son de consenso; para EV real usa precios en vivo.
- Los retráctiles sin dato de techo se asumen cerrados con lluvia probable o < 50°F.
- Probabilidades de props sin calibrar contra líneas reales (no hay histórico gratis).
