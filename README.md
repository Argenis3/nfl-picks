# NFL Picks — líneas y props con clima (V5)

Evolución de tu `Modelo_NFL_Arge` (V1–V4). Conserva las ideas buenas (ridge con
encogimiento, vida media temporal, cortes sin fuga de información, emparejamiento
exacto de nombres en The Odds API) y agrega lo que faltaba: modelo de totales,
clima pronosticado con lluvia en el centro, números clave, anclaje al mercado y un
modelo de props distribucional.

## Arranque rápido (Windows)

1. Doble clic en `INSTALAR.bat` (crea `.venv` e instala dependencias).
2. Doble clic en `ABRIR_APP.bat`. Se abre en el navegador.
3. Cada semana: pestaña **Actualizar datos** (o `ACTUALIZAR.bat`).

El ZIP trae los datos ya procesados y el backtest hecho, así que la app abre sin
descargar nada. Cada actualización baja solo la temporada en curso (~20 MB): las temporadas
pasadas vienen resumidas en `data/cache`. Para precios en vivo pega tu clave de The Odds API en la
barra lateral (o define `ODDS_API_KEY`); sin clave, la app usa las líneas de
consenso de nflverse.

Línea de comandos: `python -m nflapp.cli update | backtest | week`.
Pruebas: `python -m pytest tests`.

## Usarla desde el celular

La app detecta el celular por el navegador y cambia sola a la **vista móvil**: la
jornada queda arriba, el resto de los ajustes en un desplegable, los props salen como
tarjetas (un mercado a la vez) y las tablas muestran solo las columnas que caben. En
cualquier momento puedes cambiar de vista con el interruptor *Vista móvil* en Ajustes,
o forzarla con `?vista=movil` / `?vista=pc` al final de la URL.

Para abrirla en el celular con la app corriendo en tu PC:

1. Abre la app en la PC con `ABRIR_APP.bat`.
2. En la barra lateral, despliega **Abrir en el celular** y escanea el QR (o escribe la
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
El botón de la pestaña Datos también funciona en la nube, pero lo que baje se pierde
cuando la app se reinicia; la tarea automática es la que deja los datos guardados.

## Cómo leer la app

La pestaña **Partidos** es la principal. Arriba hay un resumen con todos los picks de
la semana ordenados por ventaja. Debajo viene una tarjeta por partido con:

- el clima en una frase, con alerta amarilla si hay viento fuerte, balón mojado o frío extremo;
- tres veredictos (spread, total y ganador), cada uno con el pick o "Sin ventaja",
  cuántas veces gana, el EV y la confianza (baja 2-5%, media 5-9%, alta 9%+);
- un desplegable con las proyecciones de props de los jugadores clave de ese partido.

Las tablas con todos los números siguen en **Tabla completa** y **Props (detalle)**.

## Disponibilidad de jugadores y props

Quién juega sale de `availability.py`, que combina el roster semanal de nflverse (IR,
cortados, practice squad), el reporte de lesiones (Out 0%, Doubtful 25%, Questionable 75%;
si el de la semana aún no sale se usa el de la anterior) y la actividad reciente (no
apareció en los 2 últimos partidos de su equipo). Los que juegan menos de 35% se ocultan.
El volumen de las bajas nuevas se reparte entre los compañeros (80% del volumen, tope +60%).
Si el QB titular no juega, el suplente hereda su volumen de pase ×0.88 y los receptores
bajan 7%.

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

**Lluvia histórica.** Hasta 2020 hay precipitación horaria numérica en la ventana
del partido. Desde 2021 solo existe el texto de nflverse ("Light Rain…"), que
subregistra la lluvia ligera (~4% de partidos mojados contra ~13% antes). Por eso
los coeficientes de lluvia se apoyan sobre todo en 2012–2020; en 2021+ algunos
partidos con llovizna cuentan como secos, lo que si acaso diluye el efecto.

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
4. **Anclaje al mercado** (`market_model.py`). Ver resultados abajo.

## Resultados del backtest (walk-forward, sin fuga)

**Spread.** El modelo de ratings no le gana a la línea de cierre (MAE 10.2 contra
9.8 del mercado). El peso óptimo del modelo sobre el mercado es λ ≈ 0–0.1. Lo digo
directo: con datos públicos no hay ventaja sistemática en spreads. Ahí el valor
está en comparar precios entre casas (pestaña Jornada con clave de Odds API) y en
los números clave.

**Totales con clima.** El mercado sí baja el total con viento y lluvia, pero se
queda corto. Ajustando la línea de cierre con los coeficientes de clima estimados
solo con temporadas anteriores (2018–2026):

| umbral (pts vs línea) | apuestas | acierto | ROI a −110 |
|---|---|---|---|
| ≥ 0.5 | 454 | 59.9% | +14.4% |
| ≥ 1.0 | 304 | 59.5% | +13.7% |
| ≥ 2.0 | 129 | 63.6% | +21.4% |

**Advertencia importante:** esto usa el clima **observado**. Al apostar solo tienes
el pronóstico, y la lluvia se pronostica peor que el viento. La ventaja real va a
ser menor. Lo honesto es tomar esta tabla como techo, no como expectativa.

**Moneyline.** La conversión spread→probabilidad usa una normal con σ ≈ 11.2
estimada por máxima verosimilitud (los favoritos de 14+ ganan ~91%).

## Props

`E[Y] = base × (pts implícitos / habituales)^e × (rival/liga)^d × exp(w·clima)`

- `base`: EWMA de los últimos partidos (vida media de 4 partidos) encogida hacia la
  media de su posición (empirical Bayes).
- `e`, `d`, `w`: GLM Poisson con `log(base)` como offset, estimado por mercado.
- Distribución: binomial negativa para conteos (recepciones, completos, TD) y
  distribución empírica de Y/μ por tramos para yardas (masa en 0, colas largas).

Efectos de clima estimados (por partido mojado): yardas de pase −8%, yardas de
recepción −18%, recepciones −12%, TD de pase −17%; viento −1.5% por mph sobre 10 en
yardas de pase. Carrera: prácticamente neutro con lluvia, +19% con nieve.

**Contra tu método V3** (frecuencia de los últimos 12), con línea proxy = mediana de
los últimos 8 a x.5, 2022–2026: el modelo nuevo tiene menor Brier en los 8 mercados
(p.ej. yardas de pase 0.235 vs 0.246). En partidos mojados o con viento ≥15 mph, el
clima solo baja el Brier de yardas de pase de 0.243 a 0.226. Calibración buena entre
10% y 90%; por debajo de 10% el modelo es demasiado pesimista (dice 8%, pasa 17%), así
que desconfía de unders "seguros" en jugadores de poco volumen.

## Limitaciones que conviene tener presentes

- Lesiones: Out se excluye, pero no se reasigna el volumen a los suplentes ni se
  ajusta el rating cuando falta el QB. Es la mejora con más valor pendiente.
- Las líneas de nflverse son de consenso; para EV real usa precios en vivo.
- Los retráctiles sin dato de techo se asumen cerrados con lluvia probable o < 50°F.
- Probabilidades de props sin calibrar contra líneas reales (no hay histórico gratis).
