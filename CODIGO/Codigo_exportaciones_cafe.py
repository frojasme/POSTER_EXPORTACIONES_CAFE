#%%=========================================================================================================================
#               UNIVERSIDAD NACIONAL DE COLOMBIA
#               Facultad de ciencias económicas
#                 Econometría II | 2026-1
#       Fabian Eduardo Rojas Mejía, Daniela Obando Rey, Juan José Romo Madroñero
#===========================================================================================================================
#%%===INSTALACIÓN DE PAQUETES===============================================================================================
# Trabajar con rutas relativas en python 
from pathlib import Path
import itertools
 
# Módulos de numpy, pandas, seaborn, matplotlib y scipy
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.stats import jarque_bera, probplot
 
# Módulos de statsmodels
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss
 
import warnings
warnings.filterwarnings("ignore")
 
# Paleta de colores y configuración de estilo
PALETTE = {
    "primary":   "#1B4F72",
    "secondary": "#2E86C1",
    "accent":    "#E67E22",
    "light":     "#AED6F1",
    "success":   "#1E8449",
    "danger":    "#C0392B",
    "bg":        "#F7F9FB",
    "grid":      "#D5D8DC",
    "text":      "#1C2833",
}
 
sns.set_theme(
    style="whitegrid",
    palette=[PALETTE["primary"], PALETTE["accent"], PALETTE["secondary"],
             PALETTE["success"], PALETTE["danger"]],
    rc={
        "axes.facecolor":    PALETTE["bg"],
        "figure.facecolor":  "white",
        "axes.edgecolor":    PALETTE["grid"],
        "axes.linewidth":    0.8,
        "grid.color":        PALETTE["grid"],
        "grid.linestyle":    "--",
        "grid.alpha":        0.7,
        "axes.titlesize":    13,
        "axes.titleweight":  "bold",
        "axes.titlecolor":   PALETTE["text"],
        "axes.labelsize":    11,
        "axes.labelcolor":   PALETTE["text"],
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "legend.fontsize":   10,
        "legend.framealpha": 0.9,
        "legend.edgecolor":  PALETTE["grid"],
        "figure.dpi":        150,
    }
)
 
def style_table_ax(ax, df, title):
    ax.axis("off")
    tbl = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 2.2)
    n_cols = len(df.columns)
    n_rows = len(df)
    for col in range(n_cols):
        cell = tbl[0, col]
        cell.set_facecolor(PALETTE["primary"])
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor(PALETTE["bg"])
    for row in range(1, n_rows + 1):
        bg = PALETTE["bg"] if row % 2 == 0 else "white"
        for col in range(n_cols):
            cell = tbl[row, col]
            cell.set_facecolor(bg)
            cell.set_text_props(color=PALETTE["text"])
            cell.set_edgecolor(PALETTE["grid"])
    ax.set_title(title, fontsize=12, fontweight="bold",
                 color=PALETTE["primary"], pad=16)
 
#===========================================================================================================================
# %%===CARGUE DE BASE DE DATOS EN PYTHON====================================================================================
 
# Obtener la ruta del directorio raíz
BASE_DIR = Path(__file__).resolve().parents[1]
 
# Obtener la ruta del directorio con los datos
DATA_DIR = BASE_DIR / "DATOS"
 
# Rutas de las bases de datos 
ruta_datos = DATA_DIR / "volumen_exportaciones.xlsx" # Base de datos de exportaciones de café en sacos de 60kg
 
#Carpeta de RESULTADOS
RESULTS_DIR = BASE_DIR / "RESULTADOS"
RESULTS_DIR.mkdir(exist_ok=True)
 
#Rutas de los resultados
RESULTS_DIR = BASE_DIR / "RESULTADOS"
 
#===========================================================================================================================
#%%===ARREGLO Y USO DE LA BASE==============================================================================================
 
# Base de datos con la serie importada a python
expo_base = pd.read_excel(ruta_datos, skiprows=6)
 
# Eliminar columnas completamente vacías
expo_base = expo_base.dropna(axis=1, how="all")
 
# Eliminar filas donde no existan exportaciones
expo_base = expo_base.dropna(subset=["Total Exportaciones"])
 
# Ver el tipo de objeto de la base de datos (Pandas.DataFrame)
print(type(expo_base))
 
# Ver primeras y últimas observaciones de la base de datos
print(expo_base.head()) # Primeras observaciones
print(expo_base.tail()) # Últimas observaciones
 
#===========================================================================================================================
#%%===INDICE TEMPORAL=====================================================================================================
 
# Convertir la columna MES a formato fecha
expo_base["MES"] = pd.to_datetime(expo_base["MES"])
 
# Agregar el índice temporal a la base de datos
expo_base.index = expo_base["MES"]
 
# Eliminar la columna MES porque ya quedó como índice temporal
expo_base = expo_base.drop(columns=["MES"])
 
# El tipo de objeto de la base de datos sigue siendo Pandas.DataFrame
print(type(expo_base))
 
# Ver primeras y últimas observaciones de la base de datos, ahora con índice temporal
print(expo_base.head()) # Primeras observaciones
print(expo_base.tail()) # Últimas observaciones
 
#===========================================================================================================================
#%%===SERIE DE TIEMPO (Exportaciones de café)===========================================================================
 
# Crear serie temporal
expo_serie = expo_base["Total Exportaciones"].copy()
 
# Convertir a numérica
expo_serie = pd.to_numeric(expo_serie, errors="coerce")
 
# Eliminar faltantes
expo_serie = expo_serie.dropna()
 
# Definir frecuencia mensual explícita
expo_serie = expo_serie.asfreq("MS")
 
# Verificar principio y final
print(expo_serie.head())
print(expo_serie.tail())
 
# Tipo de objeto
print(type(expo_serie))
 
# Estadísticas descriptivas
print("\n===== Estadísticas descriptivas =====")
print(expo_serie.describe())
 
# Verificar faltantes
print("\nValores faltantes:")
print(expo_serie.isna().sum())
 
#%%=========================================================================================================================
#METODOLOGÍA BOX-JENKINS====================================================================================================
#===========================================================================================================================
#%%===1)IDENTIFICACIÓN DEL MODELO=========================================================================================
 
# Gráfica de la serie de tiempo "Total Exportaciones"
fig, ax = plt.subplots(figsize=(12, 5))
ax.fill_between(expo_serie.index, expo_serie.values, alpha=0.15, color=PALETTE["primary"])
ax.plot(expo_serie.index, expo_serie.values, color=PALETTE["primary"], linewidth=1.6, label="Exportaciones")
media = expo_serie.mean()
ax.axhline(media, color=PALETTE["accent"], linewidth=1.3, linestyle="--", label=f"Media: {media:,.0f}")
ax.set_title("Total Exportaciones de café (En miles de sacos de 60kg)")
ax.set_xlabel("Fecha")
ax.set_ylabel("Sacos de 60kg")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.legend()
sns.despine(ax=ax, top=True, right=True)
fig.patch.set_facecolor("white")
fig.savefig(RESULTS_DIR / "01_serie_original.png", dpi=150, bbox_inches="tight")
plt.show()
 
#===========================================================================================================================
#%%===FAC y FACP - SERIE ORIGINAL==========================================================================================
 
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Autocorrelaciones · Serie original", fontsize=14, fontweight="bold", color=PALETTE["text"])
 
plot_acf(expo_serie, lags=36, alpha=0.05, bartlett_confint=False, ax=axes[0])
plot_pacf(expo_serie, lags=36, alpha=0.05, ax=axes[1])
 
for ax_i, ttl in zip(axes, ["FAC Total Exportaciones", "FACP de la serie original"]):
    ax_i.set_title(ttl, fontweight="bold", color=PALETTE["primary"])
    for line in ax_i.get_lines():
        line.set_color(PALETTE["primary"])
    for poly in ax_i.collections:
        poly.set_facecolor(PALETTE["light"])
        poly.set_alpha(0.45)
    ax_i.axhline(0, color=PALETTE["text"], linewidth=0.8)
    sns.despine(ax=ax_i, top=True, right=True)
 
plt.tight_layout()
fig.patch.set_facecolor("white")
fig.savefig(RESULTS_DIR / "02_correlaciones_serie_original.png", dpi=150, bbox_inches="tight")
plt.show()
 
#===========================================================================================================================
#%%===TESTS DE PRUEBA - SERIE ORIGINAL======================================================================================
 
# Test de Augmented Dickey Fuller (ADF) con 6 rezagos
adf_result = adfuller(expo_serie, maxlag=6, autolag=None)
 
# H0: la serie tiene raíz unitaria (no estacionaria)
# H1: la serie es estacionaria
 
print("=== Test ADF ===")
print("Estadístico ADF:", adf_result[0])
print("p-valor:", adf_result[1])
print("Rezagos usados:", adf_result[2]) 
print("Observaciones:", adf_result[3])
print("Valores críticos:")
 
for nivel, valor in adf_result[4].items():
    print(f"{nivel}: {valor}")
 
if adf_result[1] < 0.05:
    print("ADF: Rechazamos H0. Según el test, la serie es estacionaria.")
else:
    print("ADF: No rechazamos H0. Según el test, la serie no es estacionaria.")
 
 
# Test KPSS con 6 rezagos
kpss_result = kpss(expo_serie, regression="c", nlags=6)
 
# H0: la serie es estacionaria
# H1: la serie no es estacionaria
 
print("\n=== Test KPSS ===")
print("Estadístico KPSS:", kpss_result[0])
print("p-valor:", kpss_result[1])
print("Rezagos usados:", kpss_result[2])
print("Valores críticos:")
 
for nivel, valor in kpss_result[3].items():
    print(f"{nivel}: {valor}")
 
if kpss_result[1] < 0.05:
    print("KPSS: Rechazamos H0. Según el test, la serie es no estacionaria.")
else:
    print("KPSS: No rechazamos H0. Según el test, la serie es estacionaria.")
 
#===========================================================================================================================
#%%===TABLA DE RESULTADOS ADF Y KPSS=======================================================================================
 
tabla_tests = pd.DataFrame({
    "Prueba": ["ADF", "KPSS"],
    "Estadístico": [round(adf_result[0], 4), round(kpss_result[0], 4)],
    "p-valor": [round(adf_result[1], 4), round(kpss_result[1], 4)],
    "Rezagos": [adf_result[2], kpss_result[2]],
    "Conclusión": [
        "Estacionaria" if adf_result[1] < 0.05 else "No estacionaria",
        "No estacionaria" if kpss_result[1] < 0.05 else "Estacionaria"
    ]
})
 
fig, ax = plt.subplots(figsize=(10, 2))
style_table_ax(ax, tabla_tests, "Resultados pruebas de estacionariedad")
fig.patch.set_facecolor("white")
fig.savefig(RESULTS_DIR / "03_tabla_tests_estacionariedad.png", dpi=300, bbox_inches='tight')
plt.show()
 
#===========================================================================================================================
#%%===TRANSFORMACIÓN Y ESTACIONARIZACIÓN===================================================================================
 
# 1. Logaritmo
expo_log = np.log(expo_serie)
 
# 2. Descomposición estacional
descomposicion = seasonal_decompose(
    expo_log,
    model="additive",
    period=12
)
 
# Eliminar estacionalidad
expo_log_desest = (
    expo_log - descomposicion.seasonal
)
 
# Eliminar faltantes creados por la descomposición
expo_log_desest = expo_log_desest.dropna()
 
# 3. Diferenciar
expo_final = expo_log_desest.diff(1)
 
# Eliminar el NaN inicial creado por la diferencia
expo_final = expo_final.dropna()
 
fig, ax = plt.subplots(figsize=(12, 5))
ax.fill_between(expo_final.index, expo_final.values, alpha=0.15, color=PALETTE["secondary"])
ax.plot(expo_final.index, expo_final.values, color=PALETTE["secondary"], linewidth=1.4)
ax.axhline(0, color=PALETTE["text"], linewidth=0.8, linestyle="--")
ax.set_title("Serie Final: Log -> Desestacionalizada -> Diferenciada")
ax.set_xlabel("Fecha")
ax.set_ylabel("Δ log(Exportaciones)")
sns.despine(ax=ax, top=True, right=True)
fig.patch.set_facecolor("white")
fig.savefig(RESULTS_DIR / "03_serie_transformada.png", dpi=150, bbox_inches='tight')
plt.show()
 
#===========================================================================================================================
#%%===FAC y FACP - SERIE TRANSFORMADA======================================================================================
 
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Autocorrelaciones · Serie transformada", fontsize=14, fontweight="bold", color=PALETTE["text"])
 
plot_acf(expo_final, lags=36, alpha=0.05, bartlett_confint=False, ax=axes[0])
plot_pacf(expo_final, lags=36, alpha=0.05, ax=axes[1])
 
for ax_i, ttl in zip(axes, ["FAC serie transformada", "FACP serie transformada"]):
    ax_i.set_title(ttl, fontweight="bold", color=PALETTE["secondary"])
    for line in ax_i.get_lines():
        line.set_color(PALETTE["secondary"])
    for poly in ax_i.collections:
        poly.set_facecolor(PALETTE["light"])
        poly.set_alpha(0.45)
    ax_i.axhline(0, color=PALETTE["text"], linewidth=0.8)
    sns.despine(ax=ax_i, top=True, right=True)
 
plt.tight_layout()
fig.patch.set_facecolor("white")
fig.savefig(RESULTS_DIR / "04_correlaciones_serie_transformada.png", dpi=150, bbox_inches="tight")
plt.show()
 
#===========================================================================================================================
#%%===TESTS DE PRUEBA - SERIE TRANSFORMADA==================================================================================
 
# Test ADF con 6 rezagos fijos
adf_result_transf = adfuller(
    expo_final,
    maxlag=6,
    autolag=None
)
 
# H0: la serie tiene raíz unitaria (no estacionaria)
# H1: la serie es estacionaria
 
print("=== Test ADF - Serie Transformada ===")
print("Estadístico ADF:", adf_result_transf[0])
print("p-valor:", adf_result_transf[1])
print("Rezagos usados:", adf_result_transf[2])
print("Observaciones:", adf_result_transf[3])
 
print("Valores críticos:")
for nivel, valor in adf_result_transf[4].items():
    print(f"{nivel}: {valor}")
 
if adf_result_transf[1] < 0.05:
    print("ADF: Rechazamos H0. La serie transformada es estacionaria.")
else:
    print("ADF: No rechazamos H0. La serie transformada no es estacionaria.")
 
 
# Test KPSS con 6 rezagos fijos
 
kpss_result_transf = kpss(
    expo_final,
    regression="c",
    nlags=6
)
 
# H0: la serie es estacionaria
# H1: la serie no es estacionaria
 
print("\n=== Test KPSS - Serie Transformada ===")
print("Estadístico KPSS:", kpss_result_transf[0])
print("p-valor:", kpss_result_transf[1])
print("Rezagos usados:", kpss_result_transf[2])
 
print("Valores críticos:")
for nivel, valor in kpss_result_transf[3].items():
    print(f"{nivel}: {valor}")
 
if kpss_result_transf[1] < 0.05:
    print("KPSS: Rechazamos H0. La serie transformada es no estacionaria.")
else:
    print("KPSS: No rechazamos H0. La serie transformada es estacionaria.")
 
tabla_tests_transf = pd.DataFrame({
    "Prueba": ["ADF", "KPSS"],
    "Estadístico": [
        round(adf_result_transf[0], 4),
        round(kpss_result_transf[0], 4)
    ],
    "p-valor": [
        round(adf_result_transf[1], 4),
        round(kpss_result_transf[1], 4)
    ],
    "Rezagos": [
        adf_result_transf[2],
        kpss_result_transf[2]
    ],
    "Conclusión": [
        "Estacionaria" if adf_result_transf[1] < 0.05 else "No estacionaria",
        "No estacionaria" if kpss_result_transf[1] < 0.05 else "Estacionaria"
    ]
})
 
fig, ax = plt.subplots(figsize=(10, 2))
style_table_ax(ax, tabla_tests_transf, "Resultados pruebas de estacionariedad - Serie transformada")
fig.patch.set_facecolor("white")
fig.savefig(RESULTS_DIR / "05_tabla_tests_transformada.png", dpi=300, bbox_inches='tight')
plt.show()
 
#===========================================================================================================================
#%%===CRITERIOS DE SELECCIÓN (AIC/BIC) SERIE TRANSFORMADA==================================================================
 
# Rangos a explorar (basados en tu serie ya transformada)
p = range(0, 3)  # AR
q = range(0, 3)  # MA
 
resultados = []
 
print("Iniciando comparación manual de modelos...")
 
for p_val, q_val in itertools.product(p, q):
    try:
        modelo = SARIMAX(expo_final, order=(p_val, 0, q_val), trend='n')
        resultado = modelo.fit(disp=False)
        resultados.append({
            "orden": f"({p_val}, 0, {q_val})",
            "AIC": resultado.aic,
            "BIC": resultado.bic
        })
    except Exception as e:
        print(f"Error en modelo ({p_val}, 0, {q_val}): {e}")
        continue
 
# Mostrar resultados ordenados por AIC
resultados_df = pd.DataFrame(resultados).sort_values("AIC")
print("=== Mejores modelos por AIC ===")
print(resultados_df.head(5).to_string(index=False))
 
print("\n=== Mejores modelos por BIC ===")
print(resultados_df.sort_values("BIC").head(5).to_string(index=False))
 
#===========================================================================================================================
#%%===MODELO ARIMA(1,0,1)===================================================================================================
 
# Estimación del modelo
modelo_101 = SARIMAX(
    expo_final,
    order=(1,0,1),
    enforce_stationarity=False,
    enforce_invertibility=False
)
 
# Ajustar modelo
resultado_101 = modelo_101.fit(disp=False)
 
# Resumen del modelo
print(resultado_101.summary())
 
#==========================================================================================================================
#%%===TABLA RESUMEN MODELO ARIMA(1,0,1)====================================================================================
 
tabla_101 = pd.DataFrame({
    "Parámetro": resultado_101.params.index,
    "Coeficiente": np.round(resultado_101.params.values, 4),
    "Error estándar": np.round(resultado_101.bse.values, 4),
    "z": np.round(resultado_101.tvalues.values, 4),
    "P>|z|": np.round(resultado_101.pvalues.values, 4)
})
 
fig, ax = plt.subplots(figsize=(10, 3))
style_table_ax(ax, tabla_101, "Resultados modelo ARIMA(1,0,1)")
fig.patch.set_facecolor("white")
fig.savefig(RESULTS_DIR / "06_resultados_ARIMA_101.png", dpi=300, bbox_inches='tight')
plt.show()
 
#===========================================================================================================================
#%%=========================================================================================================================
# PASO 3: VALIDACIÓN DE SUPUESTOS)==========================================================================================
 
# Residuales del modelo
residuales = resultado_101.resid.dropna()
 
# Los residuales son un objeto tipo Pandas.Series
print(type(residuales))
 
# Gráfica de los residuales 
# Idealmente deben comportarse como ruido blanco:
# media cercana a cero y sin patrones visibles
 
fig, ax = plt.subplots(figsize=(12, 5))
residuales_plot = residuales.iloc[1:-1]
ax.fill_between(residuales_plot.index, residuales_plot.values, alpha=0.15, color=PALETTE["danger"])
ax.plot(residuales_plot.index, residuales_plot.values, color=PALETTE["danger"], linewidth=1.3, label="Residuales")
ax.axhline(0, color=PALETTE["text"], linewidth=1, linestyle="--", alpha=0.7)
sd = residuales_plot.std()
ax.axhline( 2 * sd, color=PALETTE["accent"], linewidth=0.8, linestyle=":", alpha=0.8, label="±2σ")
ax.axhline(-2 * sd, color=PALETTE["accent"], linewidth=0.8, linestyle=":", alpha=0.8)
ax.set_title("Residuales del modelo ARIMA(1,0,1)")
ax.set_xlabel("Fecha")
ax.set_ylabel("Valor")
ax.legend()
sns.despine(ax=ax, top=True, right=True)
fig.patch.set_facecolor("white")
fig.savefig(RESULTS_DIR / "05_residuales_modelo.png", dpi=150, bbox_inches="tight")
plt.show()
 
# Descripción de los residuales
print("\n=== Estadísticas descriptivas residuales ===")
print(residuales.describe())
 
#===========================================================================================================================
# %% FAC y FACP DE LOS RESIDUALES)==========================================================================================
 
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Autocorrelaciones · Residuales ARIMA(1,0,1)", fontsize=14, fontweight="bold", color=PALETTE["text"])
 
plot_acf(residuales, lags=24, alpha=0.05, bartlett_confint=False, ax=axes[0])
plot_pacf(residuales, lags=24, alpha=0.05, ax=axes[1])
 
for ax_i, ttl in zip(axes, ["FAC de los residuales", "FACP de los residuales"]):
    ax_i.set_title(ttl, fontweight="bold", color=PALETTE["danger"])
    for line in ax_i.get_lines():
        line.set_color(PALETTE["danger"])
    for poly in ax_i.collections:
        poly.set_facecolor("#FADBD8")
        poly.set_alpha(0.45)
    ax_i.axhline(0, color=PALETTE["text"], linewidth=0.8)
    sns.despine(ax=ax_i, top=True, right=True)
 
plt.tight_layout()
fig.patch.set_facecolor("white")
fig.savefig(RESULTS_DIR / "06_fac_facp_residuales.png", dpi=150, bbox_inches="tight")
plt.show()
 
#===========================================================================================================================
# %% TEST DE VERIFICACIÓN===================================================================================================
 
#TEST DE LJUNG-BOX==========================================================================================================
 
# H0: no existe autocorrelación en los residuales
# H1: existe autocorrelación en los residuales
 
# Se evalúan rezagos 2 y 6:
# - Lag 2: verifica autocorrelación de corto plazo.
# - Lag 6: permite revisar persistencia de autocorrelación
#   en el mediano plazo para una serie mensual.
 
ljung = acorr_ljungbox(
    residuales,
    lags=[2,6],
    return_df=True
)
 
print("\n=== Test Ljung-Box ===")
print(ljung)
 
if (ljung["lb_pvalue"] > 0.05).all():
    print("No se rechaza H0: los residuales parecen ruido blanco.")
else:
    print("Se rechaza H0: los residuales presentan autocorrelación.")
 
 
# FAC y FACP DE LOS RESIDUALES AL CUADRADO=================================================================================
 
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Autocorrelaciones · Residuales al cuadrado", fontsize=14, fontweight="bold", color=PALETTE["text"])
 
plot_acf(residuales**2, lags=24, alpha=0.05, bartlett_confint=False, ax=axes[0])
plot_pacf(residuales**2, lags=24, alpha=0.05, ax=axes[1])
 
for ax_i, ttl in zip(axes, ["FAC de los residuales al cuadrado", "FACP de los residuales al cuadrado"]):
    ax_i.set_title(ttl, fontweight="bold", color=PALETTE["success"])
    for line in ax_i.get_lines():
        line.set_color(PALETTE["success"])
    for poly in ax_i.collections:
        poly.set_facecolor("#A9DFBF")
        poly.set_alpha(0.45)
    ax_i.axhline(0, color=PALETTE["text"], linewidth=0.8)
    sns.despine(ax=ax_i, top=True, right=True)
 
plt.tight_layout()
fig.patch.set_facecolor("white")
fig.savefig(RESULTS_DIR / "07_fac_facp_residuales_cuadrado.png", dpi=150, bbox_inches="tight")
plt.show()
 
# PRUEBA ARCH DE HETEROCEDASTICIDAD=========================================================================================
 
# H0: no hay efectos ARCH (homocedasticidad)
# H1: existen efectos ARCH (heterocedasticidad)
 
arch_test = het_arch(
    residuales,
    nlags=12
)
 
print("\n=== Prueba ARCH ===")
print("LM statistic:", arch_test[0])
print("LM p-value:", arch_test[1])
 
if arch_test[1] > 0.05:
    print("No se rechaza H0: no hay evidencia de heterocedasticidad.")
else:
    print("Se rechaza H0: existen efectos ARCH.")
 
# Q-Q PLOT DE LOS RESIDUOS==================================================================================================
 
fig, ax = plt.subplots(figsize=(6, 6))
 
res_plot = residuales.iloc[1:-1]
(quantiles, values), (slope, intercept, r) = probplot(res_plot, dist="norm")
 
ax.scatter(quantiles, values, color=PALETTE["primary"], alpha=0.65, s=22, zorder=3, label="Residuales")
x_line = np.array([quantiles.min(), quantiles.max()])
ax.plot(x_line, slope * x_line + intercept, color=PALETTE["accent"], linewidth=2, label="Normal teórica")
ax.set_title("Q-Q plot de los residuos")
ax.set_xlabel("Cuantiles teóricos")
ax.set_ylabel("Cuantiles observados")
ax.legend()
sns.despine(ax=ax, top=True, right=True)
fig.patch.set_facecolor("white")
fig.savefig(RESULTS_DIR / "08_qqplot_residuales.png", dpi=150, bbox_inches="tight")
plt.show()
 
# PRUEBA DE NORMALIDAD JARQUE-BERA==========================================================================================
 
# H0: los residuos siguen una distribución normal
# H1: los residuos no siguen una distribución normal
 
jb_test = jarque_bera(
    residuales.iloc[1:-1]
)
 
print("\n=== Prueba Jarque-Bera ===")
print("Jarque-Bera statistic:", jb_test.statistic)
print("Jarque-Bera p-value:", jb_test.pvalue)
 
if jb_test.pvalue > 0.05:
    print("No se rechaza H0: los residuos siguen una distribución normal.")
else:
    print("Se rechaza H0: los residuos no siguen una distribución normal.")
 
#===========================================================================================================================
#%%===PRONÓSTICO DEL MODELO=================================================================================================
 
# Pronóstico 12 meses adelante
pronostico = resultado_101.get_forecast(steps=12)
 
# Pronóstico sobre la serie transformada
pronostico_diff = pronostico.predicted_mean
 
# Intervalos de confianza
intervalos = pronostico.conf_int()
 
# RECONSTRUCCIÓN A NIVELES==================================================================================================
 
# Último valor observado de la serie en logaritmos desestacionalizada
ultimo_valor = expo_log_desest.iloc[-1]
 
# Acumular diferencias pronosticadas
pronostico_log_desest = ultimo_valor + pronostico_diff.cumsum()
 
# REESTACIONALIZAR==========================================================================================================
 
# Obtener patrón estacional de los últimos 12 meses
estacionalidad = descomposicion.seasonal[-12:]
 
# Repetir patrón estacional para el horizonte de pronóstico
factor_estacional = np.resize(estacionalidad.values, 12)
 
# Crear índice temporal futuro
fechas_futuras = pd.date_range(
    start=expo_serie.index[-1] + pd.DateOffset(months=1),
    periods=12,
    freq="MS"
)
 
# Serie estacional futura
factor_estacional = pd.Series(
    factor_estacional,
    index=fechas_futuras
)
 
# Agregar componente estacional
pronostico_log_nivel = (
    pronostico_log_desest + factor_estacional
)
 
# RETORNAR A NIVELES ORIGINALES=============================================================================================
 
# Transformación inversa del logaritmo
pronostico_nivel = np.exp(pronostico_log_nivel)
 
# Intervalos de confianza en niveles
intervalos_nivel = np.exp(intervalos)
 
# TABLA DE PRONÓSTICO=======================================================================================================
 
tabla_pronostico = pd.DataFrame({
    "Pronóstico": pronostico_nivel,
    "Límite inferior": intervalos_nivel.iloc[:, 0],
    "Límite superior": intervalos_nivel.iloc[:, 1]
})
 
print("\n=== Pronóstico 12 meses adelante ===")
print(tabla_pronostico)
 
# Guardar tabla en Excel
tabla_pronostico.to_excel(
    RESULTS_DIR / "09_tabla_pronosticos.xlsx"
)
 
# GRÁFICA DEL PRONÓSTICO====================================================================================================
 
fig, ax = plt.subplots(figsize=(12, 6))
 
ax.plot(expo_serie.index, expo_serie.values,
        color=PALETTE["primary"], linewidth=1.8, label="Serie histórica")
 
ax.fill_between(
    pronostico_nivel.index,
    tabla_pronostico["Límite inferior"],
    tabla_pronostico["Límite superior"],
    color=PALETTE["accent"], alpha=0.25,
    label="Intervalo de confianza 95%"
)
 
ax.plot(pronostico_nivel.index, pronostico_nivel.values,
        color=PALETTE["accent"], linewidth=2.2,
        marker="none", markersize=5, label="Pronóstico")
 
ax.axvline(expo_serie.index[-1], color=PALETTE["text"],
           linewidth=1, linestyle="--", alpha=0.5)
 
ax.set_title("Pronóstico de exportaciones de café")
ax.set_xlabel("Fecha")
ax.set_ylabel("Exportaciones")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.legend()
sns.despine(ax=ax, top=True, right=True)
fig.patch.set_facecolor("white")
fig.savefig(RESULTS_DIR / "10_pronostico_exportaciones.png", dpi=150, bbox_inches="tight")
plt.show()
#===========================================================================================================================
