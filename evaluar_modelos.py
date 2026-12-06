import os
import re
import json
from collections import Counter
import nltk
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score

# ==========================================
# 0. CONFIGURAR RUTA LOCAL DE NLTK_DATA
# ==========================================
ruta_nltk_local = os.path.join(os.getcwd(), "nltk_data")
if os.path.exists(ruta_nltk_local) and ruta_nltk_local not in nltk.data.path:
    nltk.data.path.insert(0, ruta_nltk_local)
    print(f"[INFO] Usando recursos locales de NLTK desde: {ruta_nltk_local}")
else:
    print("[AVISO] No se encontró la carpeta local 'nltk_data', se usará la ruta por defecto del sistema.")


# ==========================================
# 1. EVALUACIÓN DEL CLASIFICADOR SVM (TEXTO)
# ==========================================
def evaluar_svm(ruta_json="intenciones.json"):
    print("\n" + "="*55)
    print("1. EVALUACIÓN DEL CLASIFICADOR DE INTENCIONES (SVM)")
    print("="*55)

    if not os.path.exists(ruta_json):
        print(f"[ERROR] No se encontró {ruta_json}")
        return

    try:
        stop_words = set(stopwords.words('spanish'))
        stemmer = SnowballStemmer('spanish')
    except LookupError as e:
        print(f"[ERROR] Faltan recursos dentro de 'nltk_data': {e}")
        return

    def preprocesar_texto(texto: str) -> str:
        texto = texto.lower()
        texto = re.sub(r'[^a-záéíóúñ\s]', '', texto)
        tokens = word_tokenize(texto, language='spanish')
        tokens_procesados = [stemmer.stem(p) for p in tokens if p not in stop_words]
        return " ".join(tokens_procesados)

    with open(ruta_json, "r", encoding="utf-8") as archivo:
        dataset = json.load(archivo)

    corpus, etiquetas = [], []
    for item in dataset["intenciones"]:
        for patron in item["patrones"]:
            corpus.append(preprocesar_texto(patron))
            etiquetas.append(item["tag"])

    conteo_clases = Counter(etiquetas)
    num_clases = len(conteo_clases)
    total_muestras = len(etiquetas)
    print(f"Total de patrones: {total_muestras} | Total de intenciones (clases): {num_clases}")

    # Asegurar que test_size sea al menos igual al número de clases (ej. 30% o num_clases)
    n_test = max(int(total_muestras * 0.30), num_clases)

    # Verificar si todas las clases tienen al menos 2 ejemplos para poder estratificar
    if min(conteo_clases.values()) >= 2 and (total_muestras - n_test) >= num_clases:
        X_train_txt, X_test_txt, y_train, y_test = train_test_split(
            corpus, etiquetas, test_size=n_test, random_state=42, stratify=etiquetas
        )
    else:
        print("[AVISO] Algunas intenciones tienen menos de 2 patrones. Dividiendo sin estratificación estricta.")
        X_train_txt, X_test_txt, y_train, y_test = train_test_split(
            corpus, etiquetas, test_size=0.25, random_state=42
        )

    vectorizador = TfidfVectorizer()
    X_train = vectorizador.fit_transform(X_train_txt)
    X_test = vectorizador.transform(X_test_txt)

    modelo_svm = LinearSVC(random_state=42)
    modelo_svm.fit(X_train, y_train)
    y_pred = modelo_svm.predict(X_test)

    # Métricas
    acc = accuracy_score(y_test, y_pred)
    print(f"Exactitud Global (Accuracy): {acc * 100:.2f}%\n")
    print("Reporte de Clasificación por Intención:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Guardar Matriz de Confusión (tamaño ampliado para 25 clases)
    clases_unicas = sorted(list(set(etiquetas)))
    cm = confusion_matrix(y_test, y_pred, labels=clases_unicas)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases_unicas)
    
    fig, ax = plt.subplots(figsize=(14, 12))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=90)
    plt.title("Matriz de Confusión - Clasificador SVM (25 Intenciones)")
    plt.tight_layout()
    plt.savefig("matriz_confusion_svm.png", dpi=300)
    plt.close()
    print("[OK] Gráfica guardada como 'matriz_confusion_svm.png'")


# ==========================================
# 2. EVALUACIÓN DEL MODELO VISUAL CNN (IMAGEN)
# ==========================================
def evaluar_cnn(ruta_modelo="modelo_componentes.keras", carpeta_test="dataset_test"):
    print("\n" + "="*55)
    print("2. EVALUACIÓN DEL MODELO DE VISIÓN ARTIFICIAL (CNN)")
    print("="*55)

    CLASES_VISUALES = [
        "atmega328p", "capacitor_100nf", "circuito_ne555", "conector_usbc", 
        "dht11", "diodo_1n4148", "esp32", "led_rojo", 
        "resistencia_10k", "transistor_2n2222"
    ]

    if not os.path.exists(ruta_modelo):
        print(f"[ERROR] No se encontró el modelo {ruta_modelo}")
        return
    if not os.path.exists(carpeta_test):
        print(f"[ERROR] No se encontró la carpeta de prueba '{carpeta_test}'.")
        print("Crea 'dataset_test/' con subcarpetas para cada componente si deseas evaluar la CNN.")
        return

    modelo_cnn = tf.keras.models.load_model(ruta_modelo)

    y_true = []
    y_pred = []
    confianzas_aciertos = []
    confianzas_errores = []

    for idx_clase, nombre_clase in enumerate(CLASES_VISUALES):
        ruta_clase = os.path.join(carpeta_test, nombre_clase)
        if not os.path.isdir(ruta_clase):
            print(f"[AVISO] Falta subcarpeta para la clase: {nombre_clase}")
            continue

        for archivo in os.listdir(ruta_clase):
            if archivo.lower().endswith((".jpg", ".jpeg", ".png")):
                ruta_img = os.path.join(ruta_clase, archivo)
                try:
                    # Preprocesamiento idéntico al endpoint /api/imagen
                    img = Image.open(ruta_img).convert("RGB").resize((224, 224))
                    img_array = np.expand_dims(np.array(img), axis=0)

                    predicciones = modelo_cnn.predict(img_array, verbose=0)
                    idx_pred = int(np.argmax(predicciones[0]))
                    confianza = float(predicciones[0][idx_pred]) * 100

                    y_true.append(idx_clase)
                    y_pred.append(idx_pred)

                    if idx_pred == idx_clase:
                        confianzas_aciertos.append(confianza)
                    else:
                        confianzas_errores.append(confianza)
                except Exception as e:
                    print(f"[AVISO] No se pudo procesar {ruta_img}: {e}")

    if not y_true:
        print("[ERROR] No se encontraron imágenes válidas para evaluar.")
        return

    # Métricas
    acc = accuracy_score(y_true, y_pred)
    conf_media_aciertos = np.mean(confianzas_aciertos) if confianzas_aciertos else 0.0
    conf_media_errores = np.mean(confianzas_errores) if confianzas_errores else 0.0

    print(f"Total de imágenes evaluadas: {len(y_true)}")
    print(f"Exactitud Global (Top-1 Accuracy): {acc * 100:.2f}%")
    print(f"Confianza promedio en ACIERTOS: {conf_media_aciertos:.2f}%")
    print(f"Confianza promedio en ERRORES:  {conf_media_errores:.2f}%\n")

    print("Reporte de Clasificación por Componente:")
    print(classification_report(
        y_true, y_pred, 
        labels=list(range(len(CLASES_VISUALES))), 
        target_names=CLASES_VISUALES, 
        zero_division=0
    ))

    # Guardar Matriz de Confusión
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASES_VISUALES))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASES_VISUALES)

    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(ax=ax, cmap="Greens", xticks_rotation=45)
    plt.title("Matriz de Confusión - Modelo Visual CNN")
    plt.tight_layout()
    plt.savefig("matriz_confusion_cnn.png", dpi=300)
    plt.close()
    print("[OK] Gráfica guardada como 'matriz_confusion_cnn.png'")


if __name__ == "__main__":
    evaluar_svm(ruta_json="intenciones.json")
    evaluar_cnn(ruta_modelo="modelo_componentes.keras", carpeta_test="dataset_test")
