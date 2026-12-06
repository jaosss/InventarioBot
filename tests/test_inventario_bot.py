import sys
from pathlib import Path
from io import BytesIO
import pytest
from fastapi.testclient import TestClient
from PIL import Image

# Agrega la carpeta raíz del proyecto para encontrar api.py
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_check(client):
    res = client.get("/health")
    assert res.status_code in [200, 503]
    assert "detalles" in res.json()


def test_chat_mensaje_vacio(client):
    # Debe fallar la validación de Pydantic (422)
    res = client.post("/api/chat", json={"mensaje": "   ", "historial": []})
    assert res.status_code == 422


def test_chat_consulta_valida(client):
    res = client.post("/api/chat", json={"mensaje": "Hola", "historial": []})
    assert res.status_code == 200
    assert res.json()["intencion"] == "saludo"
    assert "X-Process-Time-Ms" in res.headers  # Verifica tu middleware


def test_imagen_formato_invalido(client):
    # Debe rechazar archivos que no sean JPG/PNG (400)
    archivo_falso = ("archivo.txt", b"contenido de texto", "text/plain")
    res = client.post("/api/imagen", files={"file": archivo_falso})
    assert res.status_code == 400
    assert "Formato no soportado" in res.json()["detail"]


def test_imagen_valida_sintetica(client):
    # Crea una imagen RGB válida en memoria para probar el pipeline CNN
    img = Image.new("RGB", (300, 300), color="red")
    buffer = BytesIO()
    img.save(buffer, format="JPEG")
    buffer.seek(0)

    res = client.post("/api/imagen", files={"file": ("test.jpg", buffer, "image/jpeg")})
    assert res.status_code == 200
    datos = res.json()
    assert "componente" in datos
    assert "confianza" in datos

# pip install pytest httpx
# pytest -v