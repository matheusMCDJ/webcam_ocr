"""
Configuracao centralizada do Webcam OCR.

Altere as variaveis abaixo para ajustar o comportamento do programa.
Dois backends de OCR estao disponiveis:
  - "easyocr": Rapido (~200ms/frame), retorna bounding boxes, requer PyTorch ROCm.
  - "ollama": Mais lento (~2-5s/frame), sem bounding boxes, usa modelo de visao local.
"""

# ============================================================================
# BACKEND DE OCR
# ============================================================================
# Opcoes: "easyocr" ou "ollama"
OCR_BACKEND = "easyocr"

# ============================================================================
# CONFIGURACAO OLLAMA
# ============================================================================
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "moondream"
OLLAMA_TIMEOUT = 30  # segundos

# ============================================================================
# CONFIGURACAO EASYOCR
# ============================================================================
EASYOCR_LANGUAGES = ["pt", "en"]
EASYOCR_CONFIDENCE_THRESHOLD = 0.3

# ============================================================================
# FRAME SKIPPING
# ============================================================================
# A cada quantos frames o OCR sera executado.
# EasyOCR e rapido o suficiente para rodar a cada 5 frames.
# Ollama e mais lento — recomenda-se 15 ou mais.
OCR_EVERY_N_FRAMES = 5

# ============================================================================
# WEBCAM
# ============================================================================
WEBCAM_DEVICE = 0        # Indice da webcam (/dev/video0)
WEBCAM_MAX_WIDTH = 640   # Largura maxima do frame para OCR (pixels)
