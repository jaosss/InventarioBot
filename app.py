import os
import re
import json
import nltk
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(page_title="InventarioBot Multimodal", page_icon="🤖", layout="centered")
st.title("InventarioBot Multimodal")
st.caption("Consulta tu inventario por texto o sube la fotografía de un componente electrónico.")

# --- CARGA LOCAL DE NLTK ---
@st.cache_resource
def inicializar_nlp():
    # Registrar la ruta de tu carpeta local 'nltk_data'
    ruta_nltk_local = os.path.join(os.getcwd(), "nltk_data")
    
    if os.path.exists(ruta_nltk_local):
        if ruta_nltk_local not in nltk.data.path:
            nltk.data.path.insert(0, ruta_nltk_local)
    else:
        st.warning(f"No se encontró la carpeta local en '{ruta_nltk_local}'. Buscando en rutas del sistema...")

    from nltk.corpus import stopwords
    from nltk.stem import SnowballStemmer
    return set(stopwords.words('spanish')), SnowballStemmer('spanish')

stop_words, stemmer = inicializar_nlp()

def preprocesar_texto(texto):
    from nltk.tokenize import word_tokenize
    texto = texto.lower()
    texto = re.sub(r'[^a-záéíóúñ\s]', '', texto)
    tokens = word_tokenize(texto, language='spanish')
    tokens_procesados = [stemmer.stem(p) for p in tokens if p not in stop_words]
    return " ".join(tokens_procesados)

# --- ENTRENAMIENTO intenciones.json ---
@st.cache_resource
def entrenar_clasificador_texto():
    ruta_json = "intenciones.json"
    
    if not os.path.exists(ruta_json):
        st.error(f"No se encontró el archivo '{ruta_json}' en el repositorio.")
        st.stop()
        
    with open(ruta_json, "r", encoding="utf-8") as archivo:
        dataset_intenciones = json.load(archivo)
        
    corpus, etiquetas = [], []
    for item in dataset_intenciones["intenciones"]:
        for patron in item["patrones"]:
            corpus.append(preprocesar_texto(patron))
            etiquetas.append(item["tag"])

    vectorizador = TfidfVectorizer()
    X = vectorizador.fit_transform(corpus)
    
    modelo_svm = LinearSVC(random_state=42)
    modelo_svm.fit(X, etiquetas)
    return vectorizador, modelo_svm

vectorizador_tfidf, clasificador_svm = entrenar_clasificador_texto()

def detectar_intencion(mensaje):
    limpio = preprocesar_texto(mensaje)
    vector = vectorizador_tfidf.transform([limpio])
    return clasificador_svm.predict(vector)

# --- CARGA MODELO VISUAL CNN ---
@st.cache_resource
def cargar_modelo_visual():
    ruta_modelo = "modelo_componentes.keras"
    if os.path.exists(ruta_modelo):
        return tf.keras.models.load_model(ruta_modelo)
    return None

modelo_visual = cargar_modelo_visual()

CLASES_VISUALES = [
    "atmega328p", "capacitor_100nf", "circuito_ne555", "conector_usbc", 
    "dht11", "diodo_1n4148", "esp32", "led_rojo", 
    "resistencia_10k", "transistor_2n2222"
]

def clasificar_imagen(imagen_pil):
    if modelo_visual is None:
        return None, 0.0
    img = imagen_pil.convert("RGB").resize((224, 224))
    img_array = np.expand_dims(np.array(img), axis=0)
    predicciones = modelo_visual.predict(img_array, verbose=0)
    idx = np.argmax(predicciones)
    confianza = float(predicciones[idx]) * 100
    return CLASES_VISUALES[idx], confianza

# --- CONEXIÓN A GROQ (SECRETS DE STREAMLIT O SISTEMA OPERATIVO) ---
GROQ_API_KEY = None
try:
    GROQ_API_KEY = st.secrets.get("GROQ_API_KEY")
except Exception:
    pass

if not GROQ_API_KEY:
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("Falta configurar 'GROQ_API_KEY' en los Secrets de Streamlit o en el sistema operativo.")
    st.stop()

cliente = Groq(api_key=GROQ_API_KEY)
nombre_archivo = "componentes_electronicos.csv"

# --- FUNCION DE BUSQUEDA EN INVENTARIO ---
def buscar_en_inventario(termino_busqueda, intencion):
    if intencion == "saludo":
        return "El usuario saluda. Preséntate brevemente como InventarioBot."
    elif intencion == "despedida":
        return "El usuario se despide. Despídete cordialmente."
    elif intencion == "agradecimiento":
        return "El usuario agradece. Responde con amabilidad."

    if not os.path.exists(nombre_archivo):
        return "El archivo CSV de inventario no se encuentra en el repositorio."

    df = pd.read_csv(nombre_archivo)
    col_precio = "Precio Unitario ($)"
    col_stock = "Existencias Actuales"
    col_camino = "Próximas Existencias (En camino)"

    if col_precio in df.columns:
        df[col_precio] = pd.to_numeric(df[col_precio].astype(str).str.replace(r'[^\d.]', '', regex=True), errors='coerce').fillna(0)
    if col_stock in df.columns:
        df[col_stock] = pd.to_numeric(df[col_stock], errors='coerce').fillna(0)
    if col_camino in df.columns:
        df[col_camino] = pd.to_numeric(df[col_camino], errors='coerce').fillna(0)

    if intencion == "precio_alto":
        return f"Producto más caro:\n{df.loc[df[col_precio].idxmax()].to_dict()}"
    elif intencion == "precio_bajo":
        return f"Producto más barato:\n{df.loc[df[col_precio].idxmin()].to_dict()}"
    elif intencion == "stock_critico":
        return f"Producto con menor existencia:\n{df.loc[df[col_stock].idxmin()].to_dict()}"
    elif intencion == "en_camino":
        camino = df[df[col_camino] > 0]
        return f"Productos en camino:\n{camino.head(10).to_csv(index=False)}" if not camino.empty else "No hay pedidos en camino."

    palabras_clave = [p for p in termino_busqueda.lower().replace("_", " ").split() if len(p) > 2]
    if palabras_clave:
        mascara = df.astype(str).apply(lambda x: x.str.lower().str.contains('|'.join(palabras_clave), na=False)).any(axis=1)
        df_filtrado = df[mascara]
        if not df_filtrado.empty:
            return f"Coincidencias encontradas:\n{df_filtrado.head(15).to_csv(index=False)}"

    return f"Total productos: {len(df)}\nMuestra:\n{df.head(10).to_csv(index=False)}"

# --- INTERFAZ DE USUARIO ---
with st.sidebar:
    st.header("Reconocimiento Visual")
    archivo_foto = st.file_uploader("Sube la foto de un componente", type=["jpg", "jpeg", "png"])
    analizar_foto_btn = st.button("Analizar imagen en inventario")

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

for msg in st.session_state.mensajes:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt_usuario = st.chat_input("Escribe tu consulta sobre el inventario...")
datos_contexto = None
texto_mostrar_usuario = None

if analizar_foto_btn and archivo_foto is not None:
    imagen_subida = Image.open(archivo_foto)
    with st.sidebar:
        st.image(imagen_subida, caption="Componente cargado", use_container_width=True)
    
    componente, confianza = clasificar_imagen(imagen_subida)
    if componente:
        datos_csv = buscar_en_inventario(componente, "buscar_componente")
        datos_contexto = (
            f"VISIÓN ARTIFICIAL: Se detectó '{componente.upper()}' con {confianza:.2f}% de confianza.\n"
            f"INVENTARIO CSV:\n{datos_csv}"
        )
        texto_mostrar_usuario = f"📷 *[Imagen subida: analizándola como posible **{componente}**]*"
    else:
        st.warning("No se encontró el archivo 'modelo_componentes.keras' para analizar la imagen.")

elif prompt_usuario:
    intencion = detectar_intencion(prompt_usuario)
    datos_contexto = buscar_en_inventario(prompt_usuario, intencion)
    texto_mostrar_usuario = prompt_usuario

if datos_contexto and texto_mostrar_usuario:
    st.session_state.mensajes.append({"role": "user", "content": texto_mostrar_usuario})
    with st.chat_message("user"):
        st.markdown(texto_mostrar_usuario)

    instrucciones_sistema = (
        "Eres InventarioBot, experto en electrónica e inventarios. "
        "Responde de forma clara, concisa y usando viñetas y negritas.\n\n"
        f"Datos del sistema:\n{datos_contexto}"
    )

    historial_groq = [{"role": "system", "content": instrucciones_sistema}]
    for m in st.session_state.mensajes[-6:]:
        historial_groq.append({"role": m["role"], "content": m["content"]})

    with st.chat_message("assistant"):
        try:
            respuesta_stream = cliente.chat.completions.create(
                model="qwen/qwen3.8-27b",
                messages=historial_groq,
                stream=True
            )
            
            def generar_texto():
                for chunk in respuesta_stream:
                    # Accedemos al primer elemento de la lista choices usando [0]
                    if chunk.choices and len(chunk.choices) > 0:
                        contenido = chunk.choices[0].delta.content
                        if contenido:
                            yield contenido

            respuesta_completa = st.write_stream(generar_texto())
            st.session_state.mensajes.append({"role": "assistant", "content": respuesta_completa})
            
        except Exception as e:
            st.error(f"Error al generar respuesta: {e}")
