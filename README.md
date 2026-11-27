# Rock-Paper-Scissors Classifier with a Multilayer Perceptron

Clasificador de imágenes de **piedra, papel o tijera** usando un **Perceptrón Multicapa (ANN_MLP de OpenCV)** entrenado con características de forma extraídas de cada imagen.

---

## Idea del proyecto

En lugar de pasar los píxeles directamente a la red, se **segmenta la mano** y se calculan **6 características de forma**. Con ellas se arma una tabla (`feature_table.csv`) que alimenta al MLP.

```mermaid
flowchart LR
    A[Imágenes 30x20<br/>en grises] --> B[Mosaico único]
    B --> C[Segmentación<br/>de la mano]
    C --> D[6 características]
    D --> E[(feature_table.csv)]
    E --> F[MLP<br/>validación cruzada 5-fold]
    F --> G[Resultados]
```

## Dataset

- 2,100 imágenes en escala de grises de **30×20 píxeles**: 700 por clase (papel, piedra, tijera).
- Fondo blanco (255); la mano entra siempre por el lado derecho de la imagen.
- Las imágenes vienen de un dataset público.
- Fuente del dataset: *https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors*.

## Características extraídas

| # | Característica | Qué mide |
|---|---|---|
| 1 | `area_ratio` | Porcentaje de la imagen cubierto por la mano |
| 2 | `aspect_ratio` | Ancho / alto de la caja que rodea la mano |
| 3 | `extent` | Qué tanto llena la mano su caja |
| 4 | `solidity` | Área de la mano / área de su envolvente convexa |
| 5 | `compactness` | Qué tan cerca está la forma de un círculo |
| 6 | `finger_density` | Qué tan llena está el tercio izquierdo de la caja (lado de los dedos) |



## Estructura del repositorio

```
ia-mlp/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/          # imágenes 30x20 por clase (no se sube)
│   ├── mosaic/       # mosaico PNG + metadatos JSON
│   └── processed/    # feature_table.csv
└── src/
    ├── original_preprocessing.py  # referencia, no se ejecuta
    ├── build_mosaic.py            # carpetas -> mosaico
    ├── extract_features.py        # mosaico -> características -> CSV
    ├── mlp_base.py                # código del profesor (intacto)
    └── mlp_team.py                # versión del equipo (5-fold)
```

## Instalación

Requiere **Python 3.10 o superior**. En PowerShell (Windows):

```powershell
git clone https://github.com/owxr11/ia-mlp
cd ia-mlp
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Comprueba la instalación:

```powershell
python -c "import cv2, numpy, pandas; print(cv2.__version__)"
python -c "from cv2 import ml; print('ml OK')"
```

> **Importante:** se necesita **OpenCV 4.x**. La versión 5.x no incluye el módulo `ml` que usa el MLP.

En Mac o Linux, la activación del entorno es `source .venv/bin/activate`.

## Cómo ejecutar

**Siempre desde la raíz del repositorio**, con el entorno virtual activado:

```powershell
python src/build_mosaic.py        # 1. genera data/mosaic/
python src/extract_features.py    # 2. genera data/processed/feature_table.csv
python src/mlp_team.py            # 3. entrena y evalúa (5-fold)
```

Los pasos 1 y 2 ya están ejecutados y sus resultados están en el repositorio, así que se puede empezar directamente por el paso 3.

## Formato del CSV

`data/processed/feature_table.csv` es la entrada del MLP:

- Cabecera en la primera línea.
- 6 columnas de características y, **al final**, `label`: 0 = papel, 1 = piedra, 2 = tijera.
- 2,100 filas, ordenadas por clase.

