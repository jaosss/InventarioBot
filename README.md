# InventarioBot Multimodal

**InventarioBot Multimodal** es una plataforma inteligente diseñada para gestionar y consultar inventarios de componentes electrónicos mediante **texto en lenguaje natural** o **reconocimiento visual por fotografía**. Combina modelos clásicos de Procesamiento de Lenguaje Natural (**NLTK + SVM**), Visión Artificial (**CNN en TensorFlow/Keras**), análisis de datos con **Pandas** y la generación de respuestas del modelo de lenguaje **Groq (`qwen/qwen3.8-27b`)** bajo una arquitectura desacoplada de **REST API (FastAPI)** e interfaz web (**Streamlit**) desplegada en **Render**.

---

## Características principales

* **Arquitectura Desacoplada (REST API + Frontend):** Backend construido con **FastAPI** que expone toda la lógica de inteligencia artificial mediante endpoints REST documentados automáticamente con **Swagger (`/docs`)**, consumido por una interfaz web ligera en **Streamlit**.
* **Reconocimiento Visual de Componentes (CNN):** Permite subir fotografías (`JPG`, `JPEG`, `PNG`) de componentes electrónicos para identificarlos automáticamente mediante una red neuronal convolucional entrenada (`modelo_componentes.keras`) capaz de reconocer 10 clases (*ATmega328P, Capacitor 100nF, NE555, Conector USB-C, DHT11, Diodo 1N4148, ESP32, LED Rojo, Resistencia 10k y Transistor 2N2222*).
* **Clasificación de Intenciones (NLP + Machine Learning):** Preprocesamiento lingüístico en español con **NLTK** (tokenización, *stopwords* y *stemming* con `SnowballStemmer`) acoplado a un clasificador **TF-IDF + LinearSVC** entrenado con `intenciones.json` para detectar saludos, consultas de precios extremos, stock crítico y pedidos en camino.
* **Análisis de Datos Híbrido y Optimización de Tokens:** Utiliza **Pandas** para filtrar y calcular estadísticas exactas sobre `componentes_electronicos.csv`, enviando únicamente el contexto relevante al LLM para evitar errores de saturación (`Error 413 / 429`) y mantener una ventana de historial inteligente.

---

## Estructura del Proyecto

```text
├── api.py                        # Servidor REST API (FastAPI + NLTK + SVM + TensorFlow + Groq)
├── app.py                        # Interfaz web interactiva (Streamlit)
├── requirements.txt              # Dependencias del proyecto (optimizadas con tensorflow-cpu)
├── intenciones.json              # Dataset de patrones y etiquetas para el modelo NLP
├── componentes_electronicos.csv  # Base de datos del inventario de componentes
├── modelo_componentes.keras      # Modelo entrenado de Visión Artificial (CNN)
└── nltk_data/                    # Recursos locales de NLTK (stopwords y punkt)
```

---

## Requisitos del sistema

1. **Python 3.11 o superior**.
2. **Instalación de dependencias:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Archivo de Inventario (`componentes_electronicos.csv`):**
   Debe ubicarse en la raíz del proyecto respetando las siguientes columnas:
   ```text
   ID Artículo,Categoría,Descripción,Precio Unitario (\$),Existencias Actuales,Merma (Unidades),Próximas Existencias (En camino),Estado
   ```
4. **Variables de Entorno:**
   * `GROQ_API_KEY`: Tu clave de API de Groq (requerida por `api.py`).
   * `API_URL`: URL base donde corre la API (requerida por `app.py`, por defecto `http://localhost:8000`).

---

## Ejecución Local

Para correr el sistema completo en tu computadora, abre dos terminales en la carpeta raíz del proyecto:

**Terminal 1 — Iniciar la REST API:**
```bash
uvicorn api:app --reload --port 8000
```
* Documentación interactiva Swagger disponible en: `http://localhost:8000/docs`
* Documentación alternativa ReDoc disponible en: `http://localhost:8000/redoc`

**Terminal 2 — Iniciar la Interfaz Web (Streamlit):**
```bash
streamlit run app.py
```

---

## Despliegue en Render (2 Servicios)

El proyecto está preparado para desplegarse en **Render** separando el backend y el frontend en dos *Web Services*:

| Servicio | Archivo | Build Command | Start Command | Variables de Entorno |
| :--- | :--- | :--- | :--- | :--- |
| **1. REST API** | `api.py` | `pip install -r requirements.txt` | `uvicorn api:app --host 0.0.0.0 --port $PORT` | `GROQ_API_KEY` |
| **2. Frontend** | `app.py` | `pip install -r requirements.txt` | `streamlit run app.py --server.port $PORT --server.address 0.0.0.0` | `API_URL` *(URL del Servicio 1)* |

---

## Endpoints de la REST API

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/` | Verifica que el servidor de la API esté activo (*Health Check*). |
| `POST` | `/api/chat` | Recibe un JSON con `mensaje` e `historial`, detecta la intención con SVM, consulta el CSV y devuelve la respuesta generada por Groq. |
| `POST` | `/api/imagen` | Recibe una imagen (`multipart/form-data`), la clasifica con la CNN (`modelo_componentes.keras`), busca existencias en el CSV y genera el análisis con Groq. |

### Ejemplos de consultas que se pueden realizar:
* *¿Cuál es el producto más caro del inventario?*
* *¿Qué artículos tienen menos stock o están en estado crítico?*
* *¿Qué componentes vienen en camino o tienen próximas existencias?*
* *Subir la foto de un ESP32, resistencia o sensor DHT11 desde el panel lateral.*

---

## Guía para generar un Token de API en Groq

Para utilizar los modelos de lenguaje de Groq, necesitas generar una **API Key**:

1. **Iniciar sesión o regístrarse** en el sitio oficial de [Groq Console](https://groq.com).
2. En el menú lateral izquierdo, accede a la sección **"API Keys"**.
3. Haz clic en **"Create API Key"**, asígnale un nombre descriptivo (ej. `InventarioBot-Prod`) y confirma.
4. **Copiar y guardar el token inmediatamente**, ya que no volverá a mostrarse por seguridad.

### Recomendaciones de Seguridad
* **No subir sus llaves** a repositorios públicos como GitHub.
* Configúrelo mediante variables de entorno en Render o en un archivo `.env` local:
  ```env
  GROQ_API_KEY=tu_token_aqui_xxxxx
  API_URL=https://onrender.com
  ```
