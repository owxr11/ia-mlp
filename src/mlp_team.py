"""
mlp_team.py
Version del equipo de mlp_base.py (codigo del profesor, que se conserva intacto).

CAMBIOS respecto a mlp_base.py:
    1. Validacion cruzada de 5 particiones (5-fold) real: cada particion se usa
        exactamente una vez como prueba y las otras 4 como entrenamiento.
    2. Particiones estratificadas: cada una tiene la misma proporcion de cada clase.
    3. Resumen final: exactitud por particion, promedio +- desviacion estandar,
        mejor y peor particion, matriz de confusion sumada y metricas por clase.
    4. Un modelo guardado por particion y un archivo de resultados en results/.
    5. Hiperparametros agrupados al inicio (para los experimentos).
    6. SEED opcional (None = sin semilla fija, como el original).
NO se normalizan las caracteristicas (la linea base no lo necesito).

Se ejecuta desde la raiz del repositorio:
    python src/mlp_team.py
"""

import os
import sys
import numpy as np
import cv2
from cv2 import ml
import pandas as pd


# ======================= CONFIGURACION =======================
FOLDER_FEATURES = os.path.join("data", "processed")
FILE_FEATURES = "feature_table.csv"
RESULTS_DIR = "results"

N_FOLDS = 5
SEED = None            # None = sin semilla fija. 

# Hiperparametros (los mismos de mlp_base.py)
TRAINING_METHOD = ml.ANN_MLP_BACKPROP
PARAM1 = 0.0001        # BACKPROP: tasa de aprendizaje (weight scale)
PARAM2 = 0.01          # BACKPROP: momento
MAX_ITERATIONS = 5000
EPSILON = 0.0000001
HIDDEN_NEURONS = None  # None = n_features * 2 + 1 (como el original). O un entero.

CLASS_NAMES = ["papel", "piedra", "tijera"]   # etiquetas 0, 1, 2
# =============================================================


report_lines = []


def log(text=""):
    """Imprime en pantalla y guarda la linea para el archivo de resultados."""
    print(text)
    report_lines.append(str(text))


def class_name(i: int) -> str:
    return CLASS_NAMES[i] if i < len(CLASS_NAMES) else str(i)


def read_matrix(filename: str) -> np.ndarray:
    """Lee el CSV (cabecera en la 1a linea; la ultima columna es la etiqueta)."""
    log(f'Loading feature and label matrix "{filename}".')
    if not os.path.exists(filename):
        print(f"Error: file not found: {filename}")
        sys.exit(1)
    try:
        df = pd.read_csv(filename)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        sys.exit(1)
    mat = df.to_numpy(dtype=np.float32)
    log(f"Loaded {mat.shape[0]} samples with {mat.shape[1] - 1} features + label.\n")
    return mat


def stratified_folds(labels: np.ndarray, n_folds: int) -> list:
    """
    Devuelve una lista de n_folds arreglos de indices (uno por particion).
    Cada clase se mezcla y se reparte en partes iguales entre las particiones.
    """
    folds = [[] for _ in range(n_folds)]
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        np.random.shuffle(idx)
        for k, part in enumerate(np.array_split(idx, n_folds)):
            folds[k].extend(part.tolist())
    return [np.array(f, dtype=int) for f in folds]


def train_and_test(train_mat, train_labels, test_mat, test_labels, n_classes):
    """
    Entrena y prueba un ANN_MLP de OpenCV (misma configuracion que mlp_base.py).
    Devuelve la matriz de confusion, la exactitud y la red entrenada.
    """
    n_features = train_mat.shape[1]
    hidden = HIDDEN_NEURONS if HIDDEN_NEURONS is not None else n_features * 2 + 1
    layer_sizes = np.array([n_features, hidden, n_classes], dtype=np.int32)

    ann = ml.ANN_MLP_create()
    ann.setLayerSizes(layer_sizes)
    ann.setActivationFunction(ml.ANN_MLP_SIGMOID_SYM)
    ann.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS,
                            MAX_ITERATIONS, EPSILON))
    ann.setTrainMethod(TRAINING_METHOD, PARAM1, PARAM2)

    # One-hot encoding de las etiquetas de entrenamiento
    train_classes = np.zeros((train_mat.shape[0], n_classes), dtype=np.float32)
    train_classes[np.arange(train_mat.shape[0]), train_labels] = 1.0

    ann.train(train_mat, ml.ROW_SAMPLE, train_classes)

    _, output = ann.predict(test_mat)
    predictions = np.argmax(output, axis=1)

    confusion = np.zeros((n_classes, n_classes), dtype=np.int32)
    for truth, pred in zip(test_labels, predictions):
        confusion[truth, pred] += 1
    accuracy = np.trace(confusion) / confusion.sum()
    return confusion, accuracy, ann


def main():
    if SEED is not None:
        np.random.seed(SEED)
        cv2.setRNGSeed(SEED)

    filename = os.path.join(FOLDER_FEATURES, FILE_FEATURES)
    data = read_matrix(filename)

    features = np.ascontiguousarray(data[:, :-1], dtype=np.float32)
    labels = data[:, -1].astype(int)
    n_classes = int(labels.max()) + 1

    log(f"{N_FOLDS}-fold stratified cross-validation, {n_classes} classes.")
    log(f"Hyperparameters: method={TRAINING_METHOD}, param1={PARAM1}, param2={PARAM2}, "
        f"max_iter={MAX_ITERATIONS}, epsilon={EPSILON}, hidden={HIDDEN_NEURONS}, SEED={SEED}\n")

    folds = stratified_folds(labels, N_FOLDS)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    accuracies = []
    total_confusion = np.zeros((n_classes, n_classes), dtype=np.int32)

    for k in range(N_FOLDS):
        test_idx = folds[k]
        train_idx = np.concatenate([folds[j] for j in range(N_FOLDS) if j != k])
        np.random.shuffle(train_idx)      # mezclar el orden de entrenamiento

        train_mat = np.ascontiguousarray(features[train_idx])
        test_mat = np.ascontiguousarray(features[test_idx])

        print(f"--- Fold {k + 1}/{N_FOLDS}: training on {len(train_idx)}, "
                f"testing on {len(test_idx)} (please wait) ---")
        confusion, accuracy, ann = train_and_test(
            train_mat, labels[train_idx], test_mat, labels[test_idx], n_classes)

        ann.save(os.path.join(RESULTS_DIR, f"model_fold{k + 1}.yml"))
        accuracies.append(accuracy)
        total_confusion += confusion

        log(f"Fold {k + 1}: accuracy = {accuracy:.4f}")
        log("Confusion matrix (rows = true class, columns = predicted):")
        log(confusion)
        log()

    # ---------------------- RESUMEN ----------------------
    acc = np.array(accuracies)
    best, worst = int(np.argmax(acc)), int(np.argmin(acc))

    log("=" * 50)
    log("SUMMARY")
    log("=" * 50)
    for k, a in enumerate(acc):
        log(f"Fold {k + 1}: {a:.4f}")
    log(f"\nMean accuracy : {acc.mean():.4f}")
    log(f"Std deviation : {acc.std(ddof=1):.4f}  (sample std, ddof=1)")
    log(f"Best fold     : {best + 1} ({acc[best]:.4f})")
    log(f"Worst fold    : {worst + 1} ({acc[worst]:.4f})")

    log("\nCombined confusion matrix (sum of the 5 folds, all samples):")
    log(total_confusion)
    log(f"Accuracy of the combined matrix: "
        f"{np.trace(total_confusion) / total_confusion.sum():.4f}")

    log("\nPer-class metrics (from the combined matrix):")
    row_sums = np.maximum(total_confusion.sum(axis=1), 1)
    col_sums = np.maximum(total_confusion.sum(axis=0), 1)
    for c in range(n_classes):
        tp = total_confusion[c, c]
        log(f"  {class_name(c):8s} recall = {tp / row_sums[c]:.4f}   "
            f"precision = {tp / col_sums[c]:.4f}")

    out_file = os.path.join(RESULTS_DIR, "kfold_results.txt")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"\nResults saved in {out_file}")


if __name__ == "__main__":
    main()