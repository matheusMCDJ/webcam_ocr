"""
Ponto de entrada principal do Webcam OCR.

Este modulo integra a captura de video (WebcamCapture) com o motor de OCR
(EasyOCR ou Ollama) para realizar deteccao de texto em tempo real usando a webcam.

Estrategia de performance:
  - Frame skipping: o OCR nao roda em todos os frames, apenas a cada N frames
    (definido por OCR_EVERY_N_FRAMES). Isso evita sobrecarga, ja que o OCR e
    muito mais lento que a captura de video.
  - Thread separada: o OCR roda em uma thread background (daemon), assim o loop
    principal de video continua fluido enquanto o OCR processa.
  - Cache de resultados: o ultimo resultado do OCR e mantido e desenhado sobre
    todos os frames ate que um novo resultado fique pronto.
  - Resolucao reduzida: os frames sao redimensionados antes do OCR (640px de largura)
    para acelerar o processamento.

Backends disponiveis:
  - "easyocr": Rapido (~200ms/frame), retorna bounding boxes. Requer PyTorch ROCm.
  - "ollama": Mais lento (~2-5s/frame), sem bounding boxes, usa modelo de visao local.

Controles:
  - Pressione 'q' para encerrar o programa.
"""

import os
import sys
import threading
import time

# ============================================================================
# CONFIGURACAO ROCm PARA GPU AMD NAVI 24 (RX 6400/6500 XT)
# ============================================================================
# A GPU Navi 24 tem arquitetura gfx1034, que NAO e oficialmente suportada
# pelo ROCm. Porem, ela e compativel com gfx1030 (Navi 21/22/23).
# Esta variavel de ambiente faz o runtime HIP tratar a GPU como gfx1030.
# IMPORTANTE: deve ser definida ANTES de qualquer import do PyTorch/torch,
# pois o PyTorch verifica a GPU no momento da importacao.
# ============================================================================
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"

import cv2
import numpy as np

from video_capture import WebcamCapture
from config import (
    OCR_BACKEND,
    OCR_EVERY_N_FRAMES,
    EASYOCR_LANGUAGES,
    EASYOCR_CONFIDENCE_THRESHOLD,
    WEBCAM_DEVICE,
    WEBCAM_MAX_WIDTH,
)


def draw_results(frame: np.ndarray, results: list, scale: float) -> np.ndarray:
    """
    Desenha os resultados do OCR sobre o frame de video (modo EasyOCR).

    Para cada texto detectado, desenha:
    - Um poligono verde ao redor da regiao do texto (bounding box).
    - O texto reconhecido com a porcentagem de confianca acima do bbox.

    Args:
        frame: Frame original onde os resultados serao desenhados.
        results: Lista de (bbox, texto, confianca) retornada pelo OCREngine.
        scale: Fator de escala para converter coordenadas do frame reduzido
               (usado pelo OCR) para o frame original (exibido na tela).

    Returns:
        Frame com os bounding boxes e textos desenhados.
    """
    for bbox, text, confidence in results:
        # Converte os 4 pontos do bbox para array numpy
        pts = np.array(bbox, dtype=np.float32)

        # Aplica o fator de escala para mapear as coordenadas do frame
        # reduzido (OCR) de volta para o frame original (exibicao)
        pts = (pts * scale).astype(np.int32)

        # Desenha o poligono (bounding box) em verde ao redor do texto
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

        # Posicao para o label: canto superior esquerdo do bbox, 8px acima
        x, y = pts[0]
        label = f"{text} ({confidence:.0%})"

        # Desenha o texto reconhecido acima do bounding box
        cv2.putText(
            frame, label, (x, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
        )

    return frame


def draw_text_overlay(frame: np.ndarray, results: list) -> np.ndarray:
    """
    Exibe o texto extraido como overlay no canto inferior do frame (modo Ollama).

    Como o Ollama nao retorna bounding boxes, o texto e exibido em uma area
    semi-transparente na parte inferior do frame.

    Args:
        frame: Frame original onde o texto sera exibido.
        results: Lista de (bbox, texto, confianca) — apenas o texto e usado.

    Returns:
        Frame com o overlay de texto desenhado.
    """
    if not results:
        return frame

    # Concatena todos os textos detectados
    full_text = " | ".join(text for _, text, _ in results)
    if not full_text.strip():
        return frame

    # Quebra o texto em linhas de no maximo 80 caracteres
    max_chars = 80
    lines = []
    for i in range(0, len(full_text), max_chars):
        lines.append(full_text[i:i + max_chars])

    # Calcula dimensoes do overlay
    h, w = frame.shape[:2]
    line_height = 25
    padding = 10
    overlay_height = len(lines) * line_height + 2 * padding

    # Desenha fundo semi-transparente na parte inferior
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (0, h - overlay_height),
        (w, h),
        (0, 0, 0),
        cv2.FILLED,
    )
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Desenha cada linha de texto
    for i, line in enumerate(lines):
        y = h - overlay_height + padding + (i + 1) * line_height
        cv2.putText(
            frame, line, (padding, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
        )

    return frame


def ocr_worker(engine, frame: np.ndarray, result_holder: dict):
    """
    Funcao executada em thread separada para processar OCR sem bloquear o video.

    Recebe o frame, executa o OCR e armazena o resultado no dicionario compartilhado.
    O dicionario e usado como mecanismo de comunicacao entre a thread de OCR
    e o loop principal de video.

    Args:
        engine: Instancia do OCREngine ou OllamaOCREngine.
        frame: Frame redimensionado para processamento OCR.
        result_holder: Dicionario compartilhado com as chaves:
            - "results": lista de deteccoes (preenchida ao terminar).
            - "busy": flag booleana que indica se o OCR esta processando.
    """
    detections = engine.detect_text(frame)
    result_holder["results"] = detections
    # Sinaliza que a thread terminou e o resultado esta disponivel
    result_holder["busy"] = False


def init_engine():
    """
    Inicializa o motor de OCR baseado na configuracao OCR_BACKEND.

    Returns:
        Instancia do motor de OCR (OCREngine ou OllamaOCREngine).
    """
    if OCR_BACKEND == "ollama":
        from ocr_ollama import OllamaOCREngine

        print("Backend selecionado: Ollama")
        print(f"  Modelo: {__import__('config').OLLAMA_MODEL}")
        print(f"  Host: {__import__('config').OLLAMA_HOST}")

        engine = OllamaOCREngine()

        print("Verificando conexao com Ollama...")
        try:
            engine.health_check()
            print("Ollama conectado e modelo disponivel.")
        except (ConnectionError, RuntimeError) as e:
            print(f"\nERRO: {e}")
            sys.exit(1)

        return engine

    elif OCR_BACKEND == "easyocr":
        from ocr_engine import OCREngine

        print("Backend selecionado: EasyOCR")
        print("Carregando modelo OCR (primeira vez pode demorar)...")
        return OCREngine(
            languages=EASYOCR_LANGUAGES,
            confidence_threshold=EASYOCR_CONFIDENCE_THRESHOLD,
        )

    else:
        print(f"ERRO: Backend '{OCR_BACKEND}' nao reconhecido.")
        print("Opcoes validas: 'easyocr' ou 'ollama'")
        sys.exit(1)


def main():
    """
    Loop principal do programa.

    Fluxo de execucao:
    1. Inicializa a webcam e carrega o motor de OCR configurado.
    2. Entra no loop de captura de video.
    3. A cada N frames, dispara o OCR em uma thread separada.
    4. Enquanto o OCR processa, continua exibindo o video com os ultimos resultados.
    5. Quando o OCR termina, atualiza os resultados exibidos e imprime no terminal.
    6. Encerra ao pressionar 'q' ou se a webcam falhar.
    """
    use_ollama = OCR_BACKEND == "ollama"

    # --- Inicializacao ---

    print("Inicializando webcam...")
    cam = WebcamCapture(device=WEBCAM_DEVICE, max_width=WEBCAM_MAX_WIDTH)

    engine = init_engine()

    # Armazena os ultimos resultados do OCR para continuar desenhando
    # nos frames enquanto o proximo OCR nao termina
    last_results: list = []

    # Dicionario compartilhado com a thread de OCR.
    result_holder = {"results": [], "busy": False}

    # Contadores para calculo de FPS
    frame_count = 0
    fps_time = time.time()
    fps = 0.0

    print("Pronto. Pressione 'q' para sair.")

    # --- Loop principal ---

    try:
        while True:
            # Captura um frame em resolucao original para exibicao
            ret, frame = cam.read()
            if not ret:
                print("Erro ao capturar frame.")
                break

            # Calcula o fator de escala entre frame original e frame do OCR
            scale = cam.get_scale_factor(frame)

            # --- Disparo do OCR em thread separada ---
            if frame_count % OCR_EVERY_N_FRAMES == 0 and not result_holder["busy"]:
                ocr_frame = cam._resize(frame)
                result_holder["busy"] = True

                t = threading.Thread(
                    target=ocr_worker,
                    args=(engine, ocr_frame, result_holder),
                    daemon=True,
                )
                t.start()

            # --- Coleta dos resultados do OCR ---
            if not result_holder["busy"] and result_holder["results"]:
                last_results = result_holder["results"]
                result_holder["results"] = []

                # Imprime os textos detectados no terminal
                if last_results:
                    print(f"\n--- Textos detectados (frame {frame_count}) ---")
                    for _, text, conf in last_results:
                        if use_ollama:
                            print(f"  {text}")
                        else:
                            print(f"  [{conf:.0%}] {text}")

            # --- Renderizacao ---
            display = frame.copy()
            if use_ollama:
                display = draw_text_overlay(display, last_results)
            else:
                display = draw_results(display, last_results, scale)

            # --- Calculo de FPS ---
            frame_count += 1
            now = time.time()
            elapsed = now - fps_time
            if elapsed >= 1.0:
                fps = frame_count / elapsed if elapsed > 0 else 0
                frame_count = 0
                fps_time = now

            # Exibe o contador de FPS e o backend ativo
            backend_label = f"FPS: {fps:.1f} | {OCR_BACKEND}"
            cv2.putText(
                display, backend_label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2,
            )

            # Exibe o frame na janela "Webcam OCR"
            cv2.imshow("Webcam OCR", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
