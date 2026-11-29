import os

# 1. FORZAR CPU ANTES DE IMPORTAR TENSORFLOW
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import re
import json
import time
import logging
from io import BytesIO
import nltk
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from groq import Groq, GroqError
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# CONFIGURACIÓN DE LOGGING (MONITOREO)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("InventarioBot-API")

app = FastAPI(
    title="InventarioBot Multimodal API",
    description="API REST con monitoreo, logging y manejo de errores para inventario electrónico.",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MIDDLEWARE DE MONITOREO DE TIEMPO Y ERRORES GLOBALES
@app.middleware("http")
async def monitorear_peticiones(request: Request, call_next):
    inicio = time.perf_counter()
    ruta = request.url.path
    metodo = request.method
    
    try:
        respuesta = await call_next(request)
        duracion_ms = round((time.perf_counter() - inicio) * 1000, 2)
        respuesta.headers["X-Process-Time-Ms"] = str(duracion_ms)
        logger.info(f"{metodo} {ruta} -> Status: {respuesta.status_code} | Tiempo: {duracion_ms} ms")
        return respuesta
    except Exception as exc:
        duracion_ms = round((time.perf_counter() - inicio) * 1000, 2)
        logger.exception(f"Error no controlado en {metodo} {ruta} tras {duracion_ms} ms: {exc}")
        return JSONResponse(
            status_code=500,
            content={"error": "Error interno inesperado en el servidor.", "detalle": str(exc)}
        )

# INICIALIZAR NLTK
try:
    ruta_nltk_local = os.path.join(os.getcwd(), "nltk_data")
    if os.path.exists(ruta_nltk_local) and ruta_nltk_local not in nltk.data.path:
        nltk.data.path.insert(0, ruta_nltk_local)
    stop_words = set(stopwords.words('spanish'))
    stemmer = SnowballStemmer('spanish')
    logger.info("Recursos NLTK cargados correctamente.")
except Exception as e:
    logger.error(f"Fallo al cargar NLTK: {e}")
    raise RuntimeError("No se pudieron inicializar los recursos lingüísticos de NLTK.")

def preprocesar_texto(texto: str) -> str:
    texto = texto.lower()
    texto = re.sub(r'[^a-záéíóúñ\s]', '', texto)
    tokens = word_tokenize(texto, language='spanish')
    tokens_procesados = [stemmer.stem(p) for p in tokens if p not in stop_words]
    return " ".join(tokens_procesados)

# ENTRENAR CLASIFICADOR SVM
try:
    with open("intenciones.json", "r", encoding="utf-8") as archivo:
        dataset_intenciones = json.load(archivo)

    corpus, etiquetas = [], []
    for item in dataset_intenciones["intenciones"]:
        for patron in item["patrones"]:
            corpus.append(preprocesar_texto(patron))
            etiquetas.append(item["tag"])

    vectorizador_tfidf = TfidfVectorizer()
    X = vectorizador_tfidf.fit_transform(corpus)
    clasificador_svm = LinearSVC(random_state=42).fit(X, etiquetas)
    logger.info("Clasificador SVM entrenado con éxito.")
except Exception as e:
    logger.error(f"Error cargando intenciones.json o entrenando SVM: {e}")
    clasificador_svm = None

def detectar_intencion(mensaje: str) -> str:
    if clasificador_svm is None:
        return "buscar_componente"
    limpio = preprocesar_texto(mensaje)
    vector = vectorizador_tfidf.transform([limpio])
    return str(clasificador_svm.predict(vector)[0])

# CARGAR MODELO VISUAL CNN
ruta_modelo = "modelo_componentes.keras"
modelo_visual = None
if os.path.exists(ruta_modelo):
    try:
        modelo_visual = tf.keras.models.load_model(ruta_modelo)
        logger.info("Modelo CNN visual cargado correctamente.")
    except Exception as e:
        logger.error(f"Error al cargar {ruta_modelo}: {e}")
else:
    logger.warning(f"No se encontró el archivo {ruta_modelo}. El endpoint /api/imagen estará degradado.")

CLASES_VISUALES = [
    "atmega328p", "capacitor_100nf", "circuito_ne555", "conector_usbc", 
    "dht11", "diodo_1n4148", "esp32", "led_rojo", 
    "resistencia_10k", "transistor_2n2222"
]

# GROQ & INVENTARIO CSV (Con limpieza de espacios en la API Key)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
cliente_groq = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
if not cliente_groq:
    logger.warning("Variable de entorno GROQ_API_KEY no detectada.")

NOMBRE_CSV = "componentes_electronicos.csv"

def buscar_en_inventario(termino_busqueda: str, intencion: str) -> str:
    if intencion == "saludo":
        return "El usuario saluda. Preséntate brevemente como InventarioBot."
    elif intencion == "despedida":
        return "El usuario se despide. Despídete cordialmente."
    elif intencion == "agradecimiento":
        return "El usuario agradece. Responde con amabilidad."

    if not os.path.exists(NOMBRE_CSV):
        logger.error(f"Archivo de inventario no encontrado: {NOMBRE_CSV}")
        raise HTTPException(status_code=500, detail="Base de datos de inventario (CSV) no disponible.")

    try:
        df = pd.read_csv(NOMBRE_CSV)
    except Exception as e:
        logger.error(f"Error leyendo CSV: {e}")
        raise HTTPException(status_code=500, detail="Error al leer el archivo de inventario.")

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

def generar_respuesta_llm(datos_contexto: str, historial: list) -> str:
    if not cliente_groq:
        logger.error("Intento de llamar a Groq sin API Key configurada.")
        raise HTTPException(status_code=503, detail="Servicio de IA no configurado (falta GROQ_API_KEY).")
    
    instrucciones = (
        "Eres InventarioBot Multimodal, un asistente experto en electrónica e inventarios.\n"
        "CAPACIDADES DEL SISTEMA:\n"
        "- Sí puedes identificar y analizar fotografías de componentes electrónicos gracias a tu módulo integrado de Visión Artificial (CNN).\n"
        "- Si el usuario pregunta si puedes ver o analizar imágenes, indícale amablemente que puede subir una fotografía (JPG o PNG) en el panel lateral izquierdo ('Reconocimiento Visual') y presionar 'Analizar imagen en inventario' para identificar el componente y consultar su stock.\n"
        "- Responde siempre de forma clara, concisa y usando viñetas y negritas.\n\n"
        f"Datos del sistema:\n{datos_contexto}"
    )
    
    # Sanitizar historial para garantizar que solo lleve 'role' y 'content' válidos
    historial_limpio = [
        {"role": m["role"], "content": str(m["content"])}
        for m in historial[-6:]
        if isinstance(m, dict) and "role" in m and "content" in m
    ]
    mensajes = [{"role": "system", "content": instrucciones}] + historial_limpio
    
    try:
        completado = cliente_groq.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=mensajes,
            max_tokens=700,      # 👈 Evita superar el límite de 1,000 OTPM del plan gratuito
            temperature=0.3      # 👈 Respuestas más directas y precisas sobre el inventario
        )
        return completado.choices[0].message.content
    except GroqError as e:
        logger.error(f"Error en la API externa de Groq: {e}")
        raise HTTPException(status_code=502, detail=f"Error de Groq: {str(e)}")


# ESQUEMAS CON VALIDACIÓN
class SolicitudChat(BaseModel):
    mensaje: str = Field(..., min_length=1, max_length=500, description="Consulta del usuario")
    historial: list = Field(default=[], description="Historial reciente de conversación")

    @field_validator("mensaje")
    @classmethod
    def no_solo_espacios(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("El mensaje no puede estar vacío.")
        return v.strip()

# ENDPOINTS
@app.get("/")
def raiz():
    return {
        "servicio": "InventarioBot API",
        "documentacion": "/docs",
        "monitoreo": "/health"
    }

@app.get("/health")
def health_check():
    estado_componentes = {
        "api": "ok",
        "modelo_cnn": "cargado" if modelo_visual is not None else "no_disponible",
        "clasificador_svm": "cargado" if clasificador_svm is not None else "no_disponible",
        "inventario_csv": "disponible" if os.path.exists(NOMBRE_CSV) else "faltante",
        "groq_api_key": "configurada" if cliente_groq is not None else "faltante"
    }
    todo_ok = all(v in ["ok", "cargado", "disponible", "configurada"] for v in estado_componentes.values())
    status_code = 200 if todo_ok else 503
    
    return JSONResponse(
        status_code=status_code,
        content={
            "estado_general": "saludable" if todo_ok else "degradado",
            "detalles": estado_componentes
        }
    )

@app.post("/api/chat")
def endpoint_chat(solicitud: SolicitudChat):
    intencion = detectar_intencion(solicitud.mensaje)
    logger.info(f"Chat recibido | Intención detectada: '{intencion}'")
    
    datos_contexto = buscar_en_inventario(solicitud.mensaje, intencion)
    historial_actualizado = solicitud.historial + [{"role": "user", "content": solicitud.mensaje}]
    respuesta = generar_respuesta_llm(datos_contexto, historial_actualizado)
    
    return {
        "intencion": intencion,
        "respuesta": respuesta
    }

@app.post("/api/imagen")
async def endpoint_imagen(file: UploadFile = File(...)):
    if modelo_visual is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo de visión artificial no está disponible en el servidor."
        )
        
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        logger.warning(f"Archivo rechazado por tipo MIME inválido: {file.content_type}")
        raise HTTPException(
            status_code=400,
            detail="Formato no soportado. Sube una imagen JPG o PNG."
        )
        
    try:
        contenido = await file.read()
        if len(contenido) > 5 * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail="La imagen supera el tamaño máximo permitido (5 MB)."
            )
        imagen_pil = Image.open(BytesIO(contenido)).convert("RGB").resize((224, 224))
    except UnidentifiedImageError:
        logger.warning("Se recibió un archivo corrupto o que no es una imagen válida.")
        raise HTTPException(
            status_code=400,
            detail="El archivo enviado está dañado o no es una imagen válida."
        )
        
    img_array = np.expand_dims(np.array(imagen_pil), axis=0)
    predicciones = modelo_visual.predict(img_array, verbose=0)
    idx = int(np.argmax(predicciones[0]))
    componente = CLASES_VISUALES[idx]
    confianza = round(float(predicciones[0][idx]) * 100, 2)
    
    logger.info(f"Imagen clasificada -> Componente: '{componente}' | Confianza: {confianza}%")
    
    datos_csv = buscar_en_inventario(componente, "buscar_componente")
    datos_contexto = (
        f"VISIÓN ARTIFICIAL: Se detectó '{componente.upper()}' con {confianza}% de confianza.\n"
        f"INVENTARIO CSV:\n{datos_csv}"
    )
    respuesta = generar_respuesta_llm(
        datos_contexto,
        [{"role": "user", "content": f"Analiza el componente {componente}"}]
    )
    
    return {
        "componente": componente,
        "confianza": confianza,
        "respuesta": respuesta
    }
