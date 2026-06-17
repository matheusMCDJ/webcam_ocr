"""
Motor de OCR via Ollama API (modelo de visao local).

Usa o modelo moondream (ou outro modelo de visao disponivel no Ollama)
para extrair texto de frames de video. Comunica-se com o Ollama via
API HTTP REST, sem dependencias externas alem de cv2 e numpy.

Diferente do EasyOCR, o Ollama nao retorna bounding boxes — apenas
o texto extraido da imagem como um todo.
"""

import base64
import json
import urllib.request
import urllib.error

import cv2
import numpy as np

from config import OLLAMA_HOST, OLLAMA_MODEL, OLLAMA_TIMEOUT


class OllamaOCREngine:
    """
    Motor de OCR que utiliza o Ollama com modelo de visao para extrair texto.

    Envia frames codificados como JPEG base64 para a API do Ollama e recebe
    o texto extraido. Retorna no formato compativel com o EasyOCR:
    [(bbox_ficticio, texto, 1.0)] para manter a interface uniforme.

    Atributos:
        host: URL base do servidor Ollama.
        model: Nome do modelo de visao a ser usado.
        timeout: Timeout em segundos para requisicoes HTTP.
    """

    def __init__(self, host: str = OLLAMA_HOST, model: str = OLLAMA_MODEL,
                 timeout: int = OLLAMA_TIMEOUT):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout

    def health_check(self) -> bool:
        """
        Verifica se o Ollama esta acessivel e o modelo esta disponivel.

        Faz um GET em /api/tags e verifica se o modelo configurado
        aparece na lista de modelos instalados.

        Returns:
            True se o Ollama esta rodando e o modelo esta disponivel.

        Raises:
            ConnectionError: Se o Ollama nao esta acessivel.
            RuntimeError: Se o modelo nao esta instalado.
        """
        url = f"{self.host}/api/tags"
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError) as e:
            raise ConnectionError(
                f"Nao foi possivel conectar ao Ollama em {self.host}. "
                f"Verifique se o container esta rodando.\n"
                f"Erro: {e}"
            )

        model_names = [m["name"] for m in data.get("models", [])]
        # Verifica tanto o nome exato quanto com tag :latest
        if not any(self.model in name for name in model_names):
            raise RuntimeError(
                f"Modelo '{self.model}' nao encontrado no Ollama.\n"
                f"Modelos disponiveis: {', '.join(model_names)}\n"
                f"Para instalar, execute: docker exec ollama-amd ollama pull {self.model}"
            )

        return True

    def detect_text(self, frame: np.ndarray) -> list[tuple[list, str, float]]:
        """
        Extrai texto de um frame usando o modelo de visao do Ollama.

        Codifica o frame como JPEG base64, envia para a API /api/generate
        com um prompt de extracao de texto, e retorna o resultado no formato
        compativel com o EasyOCR: [(bbox, texto, confianca)].

        Como o Ollama nao fornece bounding boxes, um bbox ficticio e usado
        e a confianca e sempre 1.0.

        Args:
            frame: Imagem BGR como array numpy (H, W, 3).

        Returns:
            Lista com uma unica tupla contendo:
                - bbox: [[0,0], [0,0], [0,0], [0,0]] (ficticio)
                - texto: Texto extraido da imagem.
                - confianca: 1.0 (sem informacao de confianca do Ollama).
            Lista vazia se nenhum texto for detectado ou em caso de erro.
        """
        # Codifica o frame como JPEG e converte para base64
        success, jpeg_buf = cv2.imencode(".jpg", frame)
        if not success:
            return []

        img_b64 = base64.b64encode(jpeg_buf.tobytes()).decode("utf-8")

        # Monta a requisicao para a API do Ollama
        payload = {
            "model": self.model,
            "prompt": "Extract all visible text from this image. "
                      "Return ONLY the text content, nothing else. "
                      "If there is no text, respond with an empty string.",
            "images": [img_b64],
            "stream": False,
        }

        body = json.dumps(payload).encode("utf-8")
        url = f"{self.host}/api/generate"
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, json.JSONDecodeError):
            return []

        text = data.get("response", "").strip()
        if not text:
            return []

        # Retorna no formato compativel: bbox ficticio, texto, confianca 1.0
        dummy_bbox = [[0, 0], [0, 0], [0, 0], [0, 0]]
        return [(dummy_bbox, text, 1.0)]
