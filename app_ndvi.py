# -*- coding: utf-8 -*-
"""
Aplicación NDVI - Streamlit
============================
Sube una imagen (idealmente multiespectral con banda NIR) y obtén:
  1) La imagen original
  2) El NDVI calculado
  3) Un análisis extra (histograma, clasificación de cobertura y estadísticas)

Cómo ejecutar:
    1) Instala dependencias:  pip install -r requirements.txt
    2) Ejecuta:                streamlit run app_ndvi.py

El programa abrirá automáticamente una pestaña en tu navegador con la interfaz.
"""

import io
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image

# rasterio es opcional: solo se necesita para leer TIFF multibanda georreferenciados
try:
    import rasterio
    RASTERIO_OK = True
except ImportError:
    RASTERIO_OK = False


# ---------------------------------------------------------------------------
# Configuración general de la página
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Análisis NDVI",
    page_icon="🌱",
    layout="wide",
)

st.title("🌱 Analizador de NDVI")
st.caption(
    "Sube una imagen multiespectral (TIFF con banda NIR) o una imagen RGB "
    "junto a su banda NIR por separado, para calcular el Índice de "
    "Vegetación de Diferencia Normalizada (NDVI)."
)


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------
def leer_tiff_multibanda(archivo):
    """Lee un TIFF multibanda con rasterio y devuelve un array (bandas, alto, ancho)."""
    with rasterio.MemoryFile(archivo.read()) as memfile:
        with memfile.open() as dataset:
            arr = dataset.read().astype(np.float32)
    return arr  # shape: (n_bandas, H, W)


def leer_imagen_generica(archivo):
    """Lee png/jpg/jpeg con PIL y devuelve array (H, W, 3)."""
    img = Image.open(archivo).convert("RGB")
    return np.array(img).astype(np.float32)


def normalizar_para_mostrar(banda):
    """Normaliza una banda a rango 0-255 (uint8) para visualizarla como imagen."""
    banda = banda.astype(np.float32)
    minimo, maximo = np.nanpercentile(banda, 2), np.nanpercentile(banda, 98)
    if maximo - minimo < 1e-6:
        maximo = minimo + 1
    banda_norm = np.clip((banda - minimo) / (maximo - minimo), 0, 1)
    return (banda_norm * 255).astype(np.uint8)


def calcular_ndvi(red, nir):
    """Calcula el NDVI = (NIR - RED) / (NIR + RED), evitando división por cero."""
    red = red.astype(np.float32)
    nir = nir.astype(np.float32)
    denom = nir + red
    denom[denom == 0] = 1e-6
    ndvi = (nir - red) / denom
    return np.clip(ndvi, -1, 1)


def redimensionar_si_necesario(banda_a, banda_b):
    """Redimensiona banda_b al tamaño de banda_a si no coinciden."""
    if banda_a.shape != banda_b.shape:
        img_b = Image.fromarray(banda_b.astype(np.float32))
        img_b = img_b.resize((banda_a.shape[1], banda_a.shape[0]), Image.BILINEAR)
        return np.array(img_b)
    return banda_b


def clasificar_cobertura(ndvi, umbral_agua, umbral_suelo, umbral_veg_baja):
    """Clasifica cada pixel del NDVI en 4 clases de cobertura."""
    clases = np.zeros(ndvi.shape, dtype=np.uint8)
    clases[ndvi < umbral_agua] = 0                                   # Agua / nubes / sombra
    clases[(ndvi >= umbral_agua) & (ndvi < umbral_suelo)] = 1        # Suelo desnudo / urbano
    clases[(ndvi >= umbral_suelo) & (ndvi < umbral_veg_baja)] = 2    # Vegetación baja / estresada
    clases[ndvi >= umbral_veg_baja] = 3                              # Vegetación densa / sana
    return clases


NOMBRES_CLASES = [
    "Agua / sombra / nubes",
    "Suelo desnudo / urbano",
    "Vegetación baja / estresada",
    "Vegetación densa / sana",
]
COLORES_CLASES = ["#2b6cb0", "#c2a878", "#a3d977", "#1a6b1a"]


# ---------------------------------------------------------------------------
# Barra lateral: carga de archivo y opciones
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Opciones")

    modo = st.radio(
        "Tipo de entrada",
        [
            "TIFF multiespectral (una sola imagen con banda NIR)",
            "Dos imágenes separadas (RGB + NIR)",
        ],
        help="Elige según el tipo de archivo que tengas disponible.",
    )

    st.subheader("📤 Carga de archivo(s)")

    archivo_principal = None
    archivo_nir = None

    if modo.startswith("TIFF"):
        archivo_principal = st.file_uploader(
            "Sube tu imagen TIFF multiespectral",
            type=["tif", "tiff"],
        )
        col_a, col_b = st.columns(2)
        with col_a:
            indice_red = st.number_input("Banda ROJA (índice, empieza en 1)", min_value=1, value=1, step=1)
        with col_b:
            indice_nir = st.number_input("Banda NIR (índice, empieza en 1)", min_value=1, value=4, step=1)
    else:
        archivo_principal = st.file_uploader(
            "Sube la imagen RGB (jpg/png/tif)",
            type=["jpg", "jpeg", "png", "tif", "tiff"],
        )
        archivo_nir = st.file_uploader(
            "Sube la banda NIR (imagen en escala de grises)",
            type=["jpg", "jpeg", "png", "tif", "tiff"],
        )

    st.subheader("🎨 Visualización NDVI")
    paleta = st.selectbox(
        "Paleta de color para el NDVI",
        ["RdYlGn", "viridis", "PiYG", "BrBG"],
        index=0,
    )

    st.subheader("🧪 Umbrales de clasificación")
    umbral_agua = st.slider("Límite: Agua/sombra", -1.0, 0.5, 0.0, 0.01)
    umbral_suelo = st.slider("Límite: Suelo desnudo", umbral_agua, 0.6, 0.2, 0.01)
    umbral_veg_baja = st.slider("Límite: Vegetación baja→densa", umbral_suelo, 1.0, 0.4, 0.01)

    st.markdown("---")
    st.caption(
        "💡 Consejo: en imágenes de dron/satélite, la banda NIR suele ser la "
        "banda 4 (después de R, G, B). Verifica el orden de bandas de tu sensor."
    )


# ---------------------------------------------------------------------------
# Procesamiento principal
# ---------------------------------------------------------------------------
red_band = None
nir_band = None
rgb_para_mostrar = None
error_msg = None

if modo.startswith("TIFF"):
    if archivo_principal is not None:
        if not RASTERIO_OK:
            error_msg = (
                "No está instalada la librería 'rasterio'. Instálala con: "
                "pip install rasterio"
            )
        else:
            try:
                bandas = leer_tiff_multibanda(archivo_principal)  # (n_bandas, H, W)
                n_bandas = bandas.shape[0]
                if indice_red > n_bandas or indice_nir > n_bandas:
                    error_msg = (
                        f"El archivo tiene {n_bandas} banda(s), pero pediste "
                        f"la banda {indice_red} (Rojo) o {indice_nir} (NIR)."
                    )
                else:
                    red_band = bandas[indice_red - 1]
                    nir_band = bandas[indice_nir - 1]
                    if n_bandas >= 3:
                        r_disp = normalizar_para_mostrar(bandas[0])
                        g_disp = normalizar_para_mostrar(bandas[1])
                        b_disp = normalizar_para_mostrar(bandas[2])
                        rgb_para_mostrar = np.dstack([r_disp, g_disp, b_disp])
                    else:
                        rgb_para_mostrar = np.dstack([normalizar_para_mostrar(red_band)] * 3)
            except Exception as e:
                error_msg = f"No se pudo leer el archivo TIFF: {e}"
else:
    if archivo_principal is not None and archivo_nir is not None:
        try:
            rgb_img = leer_imagen_generica(archivo_principal)
            nir_img = leer_imagen_generica(archivo_nir)
            red_band = rgb_img[:, :, 0]
            nir_gray = nir_img.mean(axis=2)  # a escala de grises si venía en RGB
            nir_band = redimensionar_si_necesario(red_band, nir_gray)
            rgb_para_mostrar = rgb_img.astype(np.uint8)
        except Exception as e:
            error_msg = f"No se pudieron leer las imágenes: {e}"


# ---------------------------------------------------------------------------
# Interfaz de resultados: 3 pantallas (tabs)
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["🖼️ Imagen original", "🌿 NDVI", "📊 Análisis extra"])

if error_msg:
    st.error(error_msg)

if red_band is None or nir_band is None:
    with tab1:
        st.info("Sube un archivo en la barra lateral para comenzar.")
else:
    ndvi = calcular_ndvi(red_band, nir_band)

    # --- Pantalla 1: Imagen original -------------------------------------
    with tab1:
        st.subheader("Imagen original (RGB aproximado)")
        st.image(rgb_para_mostrar, use_container_width=True)
        st.caption(f"Dimensiones: {red_band.shape[1]} x {red_band.shape[0]} píxeles")

    # --- Pantalla 2: NDVI ---------------------------------------------------
    with tab2:
        st.subheader("Mapa de NDVI")
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(ndvi, cmap=paleta, vmin=-1, vmax=1)
        ax.axis("off")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("NDVI")
        st.pyplot(fig)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
        st.download_button(
            "⬇️ Descargar mapa NDVI (PNG)",
            data=buf.getvalue(),
            file_name="ndvi_mapa.png",
            mime="image/png",
        )

    # --- Pantalla 3: Análisis extra ------------------------------------
    with tab3:
        st.subheader("Estadísticas del NDVI")
        ndvi_validos = ndvi[~np.isnan(ndvi)]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Media", f"{np.mean(ndvi_validos):.3f}")
        c2.metric("Mediana", f"{np.median(ndvi_validos):.3f}")
        c3.metric("Mínimo", f"{np.min(ndvi_validos):.3f}")
        c4.metric("Máximo", f"{np.max(ndvi_validos):.3f}")

        st.markdown("---")
        col_hist, col_clas = st.columns(2)

        with col_hist:
            st.markdown("**Histograma de valores NDVI**")
            fig_h, ax_h = plt.subplots(figsize=(5, 4))
            ax_h.hist(ndvi_validos.flatten(), bins=50, color="#2f8f4e")
            ax_h.set_xlabel("NDVI")
            ax_h.set_ylabel("Cantidad de píxeles")
            st.pyplot(fig_h)

        with col_clas:
            st.markdown("**Clasificación de cobertura**")
            clases = clasificar_cobertura(ndvi, umbral_agua, umbral_suelo, umbral_veg_baja)
            cmap_clases = plt.matplotlib.colors.ListedColormap(COLORES_CLASES)
            fig_c, ax_c = plt.subplots(figsize=(5, 4))
            ax_c.imshow(clases, cmap=cmap_clases, vmin=0, vmax=3)
            ax_c.axis("off")
            st.pyplot(fig_c)

        st.markdown("---")
        st.markdown("**Porcentaje de área por clase de cobertura**")
        total_px = clases.size
        porcentajes = [(clases == i).sum() / total_px * 100 for i in range(4)]

        fig_p, ax_p = plt.subplots(figsize=(5, 5))
        ax_p.pie(
            porcentajes,
            labels=NOMBRES_CLASES,
            autopct="%1.1f%%",
            colors=COLORES_CLASES,
            textprops={"fontsize": 9},
        )
        st.pyplot(fig_p)

        st.markdown("---")
        st.markdown("**Interpretación rápida**")
        st.write(
            f"- 🌊 Agua/sombra/nubes: {porcentajes[0]:.1f}% del área\n"
            f"- 🟤 Suelo desnudo/urbano: {porcentajes[1]:.1f}% del área\n"
            f"- 🟢 Vegetación baja o estresada: {porcentajes[2]:.1f}% del área\n"
            f"- 🌳 Vegetación densa y sana: {porcentajes[3]:.1f}% del área\n"
        )
        if porcentajes[3] < 20:
            st.warning(
                "La proporción de vegetación densa es baja. Esto podría indicar "
                "estrés hídrico, suelo degradado, época seca o una zona con poca "
                "cobertura vegetal natural."
            )
        elif porcentajes[3] > 60:
            st.success(
                "La zona presenta una alta proporción de vegetación densa y sana."
            )
