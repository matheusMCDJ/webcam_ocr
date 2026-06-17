"""
Modulo do motor de OCR (Reconhecimento Optico de Caracteres).

Encapsula o EasyOCR para realizar deteccao e reconhecimento de texto
em imagens capturadas pela webcam. O EasyOCR utiliza internamente:
  - CRAFT (Character Region Awareness for Text Detection) para detectar regioes de texto.
  - CRNN (Convolutional Recurrent Neural Network) para reconhecer os caracteres.

Os modelos sao carregados na GPU (AMD via ROCm) para acelerar o processamento.
Na primeira execucao, os modelos sao baixados automaticamente (~100MB)
e armazenados em ~/.EasyOCR/model/.
"""

import easyocr
import numpy as np


class OCREngine:
    """
    Wrapper do EasyOCR para deteccao de texto em frames de video.

    Configura o EasyOCR com suporte a portugues e ingles, utilizando
    a GPU AMD via ROCm/HIP para acelerar a inferencia dos modelos.

    Atributos:
        confidence_threshold: Limite minimo de confianca (0.0 a 1.0) para
                              considerar uma deteccao valida. Deteccoes com
                              confianca abaixo desse valor sao descartadas.
        reader: Instancia do easyocr.Reader com os modelos carregados.
    """

    def __init__(self, languages: list[str] | None = None, confidence_threshold: float = 0.3):
        """
        Inicializa o motor de OCR e carrega os modelos na memoria/GPU.

        Na primeira execucao, os modelos serao baixados da internet.
        Nas execucoes seguintes, serao carregados do cache local (~/.EasyOCR/model/).

        Args:
            languages: Lista de idiomas para reconhecimento.
                       Default: ['pt', 'en'] (portugues e ingles).
                       Idiomas disponiveis: https://www.jaided.ai/easyocr/
            confidence_threshold: Confianca minima para aceitar uma deteccao.
                                  0.3 = 30% - valor baixo para capturar mais texto,
                                  mesmo com menor certeza (util para texto de camera
                                  que pode estar borrado ou em angulo).
        """
        if languages is None:
            languages = ["pt", "en"]

        self.confidence_threshold = confidence_threshold

        # gpu=True: utiliza a GPU AMD via ROCm/HIP (PyTorch ROCm).
        # A variavel HSA_OVERRIDE_GFX_VERSION deve estar definida antes
        # da importacao do PyTorch para GPUs Navi 24 (gfx1034 -> gfx1030).
        self.reader = easyocr.Reader(languages, gpu=True)

    def detect_text(self, frame: np.ndarray) -> list[tuple[list, str, float]]:
        """
        Executa a deteccao e reconhecimento de texto em um frame.

        O processo ocorre em duas etapas internas do EasyOCR:
        1. Deteccao (CRAFT): localiza regioes retangulares onde ha texto na imagem.
        2. Reconhecimento (CRNN): le o conteudo textual de cada regiao detectada.

        Args:
            frame: Imagem BGR como array numpy (H, W, 3). Geralmente o frame
                   ja redimensionado pela WebcamCapture para melhor performance.

        Returns:
            Lista de tuplas (bbox, texto, confianca) onde:
                - bbox: Lista de 4 pontos [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                        representando os vertices do bounding box do texto detectado.
                - texto: String com o texto reconhecido.
                - confianca: Float entre 0.0 e 1.0 indicando a certeza do reconhecimento.
            Apenas deteccoes com confianca >= confidence_threshold sao retornadas.
        """
        # readtext() retorna uma lista de (bbox, texto, confianca) para cada texto encontrado
        results = self.reader.readtext(frame)

        # Filtra resultados abaixo do limiar de confianca
        filtered = []
        for bbox, text, confidence in results:
            if confidence >= self.confidence_threshold:
                filtered.append((bbox, text, confidence))

        return filtered
