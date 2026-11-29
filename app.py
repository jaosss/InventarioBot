import os
import requests
import streamlit as st
from PIL import Image

st.set_page_config(page_title="InventarioBot Multimodal", page_icon="🤖", layout="centered")
st.title("InventarioBot Multimodal")
st.caption("Consulta tu inventario por texto o sube la fotografía de un componente electrónico.")

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

def verificar_estado_api():
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        if r.status_code == 200:
            return "🟢 API en línea y saludable"
        return "🟡 API activa (servicio degradado)"
    except requests.exceptions.RequestException:
        return "🔴 API sin respuesta (iniciando en Render o desconectada)"

def manejar_error_http(respuesta: requests.Response) -> str:
    try:
        detalle = respuesta.json().get("detail") or respuesta.json().get("error")
    except Exception:
        detalle = respuesta.text
    return f"Error ({respuesta.status_code}): {detalle}"

with st.sidebar:
    st.header("Reconocimiento Visual")
    archivo_foto = st.file_uploader("Sube la foto de un componente", type=["jpg", "jpeg", "png"])
    analizar_foto_btn = st.button("Analizar imagen en inventario")
    
    st.divider()
    st.subheader("Monitoreo del Sistema")
    st.caption(verificar_estado_api())
    if st.button("Verificar estado de API"):
        st.rerun()

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

for msg in st.session_state.mensajes:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt_usuario = st.chat_input("Escribe tu consulta sobre el inventario...")

# --- FLUJO 1: ANÁLISIS DE IMAGEN ---
if analizar_foto_btn:
    if archivo_foto is None:
        st.sidebar.warning("Por favor selecciona una imagen primero.")
    else:
        imagen_subida = Image.open(archivo_foto)
        with st.sidebar:
            st.image(imagen_subida, caption="Componente cargado", use_container_width=True)
        
        with st.spinner("Analizando componente en la API..."):
            try:
                archivo_foto.seek(0)
                files = {"file": (archivo_foto.name, archivo_foto.getvalue(), archivo_foto.type)}
                res = requests.post(f"{API_URL}/api/imagen", files=files, timeout=60)
                
                if res.status_code != 200:
                    st.error(manejar_error_http(res))
                else:
                    datos = res.json()
                    texto_usuario = f"📷 *[Imagen subida: detectado **{datos['componente']}** ({datos['confianza']}%)]*"
                    st.session_state.mensajes.append({"role": "user", "content": texto_usuario})
                    with st.chat_message("user"):
                        st.markdown(texto_usuario)

                    st.session_state.mensajes.append({"role": "assistant", "content": datos["respuesta"]})
                    with st.chat_message("assistant"):
                        st.markdown(datos["respuesta"])

            except requests.exceptions.Timeout:
                st.error("⏳ La API tardó demasiado en responder. Si está en Render gratuito, espera 30 segundos e inténtalo de nuevo.")
            except requests.exceptions.ConnectionError:
                st.error("🔌 No se pudo establecer conexión con el servidor de la API.")
            except Exception as e:
                st.error(f"Error inesperado en la aplicación: {e}")

# --- FLUJO 2: CONSULTA DE TEXTO ---
elif prompt_usuario:
    st.session_state.mensajes.append({"role": "user", "content": prompt_usuario})
    with st.chat_message("user"):
        st.markdown(prompt_usuario)

    with st.spinner("Consultando inventario..."):
        try:
            payload = {
                "mensaje": prompt_usuario,
                "historial": st.session_state.mensajes[:-1]
            }
            res = requests.post(f"{API_URL}/api/chat", json=payload, timeout=60)
            
            if res.status_code != 200:
                st.error(manejar_error_http(res))
            else:
                datos = res.json()
                st.session_state.mensajes.append({"role": "assistant", "content": datos["respuesta"]})
                with st.chat_message("assistant"):
                    st.markdown(datos["respuesta"])

        except requests.exceptions.Timeout:
            st.error("⏳ Tiempo de espera agotado. El servidor puede estar despertando en Render.")
        except requests.exceptions.ConnectionError:
            st.error("🔌 No se pudo conectar con la API REST.")
        except Exception as e:
            st.error(f"Error inesperado: {e}")