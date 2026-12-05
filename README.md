# Analizador de NDVI

Aplicación en Python (Streamlit) que calcula el índice NDVI = (NIR - RED) / (NIR + RED)
a partir de un TIFF multibanda o de dos imágenes (RGB y NIR). Muestra el mapa,
un histograma y una clasificación de cobertura en cuatro clases.

## Ejecutar
```bash
pip install -r requirements.txt
streamlit run app_ndvi.py
```

## Notas
Los umbrales de clasificación son ajustables y orientativos; no están calibrados
con mediciones de campo.
