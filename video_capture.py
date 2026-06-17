"""
Modulo de captura de video via webcam.

Responsavel por encapsular a logica de captura de frames usando OpenCV,
alem de fornecer metodos para redimensionar os frames antes de enviar
ao motor de OCR, melhorando a performance do reconhecimento.
"""

import cv2
import numpy as np


class WebcamCapture:
    """
    Classe que encapsula a captura de video da webcam usando OpenCV.

    Fornece metodos para ler frames em resolucao original (para exibicao)
    e em resolucao reduzida (para processamento OCR mais rapido).

    Atributos:
        cap: Objeto cv2.VideoCapture que gerencia a conexao com a webcam.
        max_width: Largura maxima (em pixels) para redimensionamento dos frames
                   enviados ao OCR. Frames maiores que esse valor serao reduzidos
                   proporcionalmente. Default: 640px.
    """

    def __init__(self, device: int = 0, max_width: int = 640):
        """
        Inicializa a captura de video.

        Args:
            device: Indice do dispositivo de video (0 = webcam padrao, /dev/video0).
            max_width: Largura maxima em pixels para o redimensionamento OCR.
                       Valores menores = OCR mais rapido, porem menos preciso.
                       Valores maiores = OCR mais lento, porem mais preciso.
        """
        # Abre a conexao com a webcam usando o indice do dispositivo
        self.cap = cv2.VideoCapture(device)

        # Verifica se a webcam foi aberta com sucesso
        if not self.cap.isOpened():
            raise RuntimeError(f"Nao foi possivel abrir a webcam (device {device})")

        self.max_width = max_width

    def read(self) -> tuple[bool, np.ndarray | None]:
        """
        Captura um frame da webcam em resolucao original.

        Usado para exibir o video na tela sem perda de qualidade.
        Os bounding boxes do OCR sao desenhados sobre este frame.

        Returns:
            Tupla (sucesso, frame):
                - sucesso: True se o frame foi capturado, False em caso de erro.
                - frame: Array numpy (H, W, 3) com a imagem BGR, ou None se falhou.
        """
        ret, frame = self.cap.read()
        if not ret:
            return False, None
        return True, frame

    def read_for_ocr(self) -> tuple[bool, np.ndarray | None]:
        """
        Captura um frame e ja o redimensiona para processamento OCR.

        Combina captura + redimensionamento em uma unica chamada.
        Util quando se quer apenas o frame processado, sem precisar do original.

        Returns:
            Tupla (sucesso, frame_redimensionado):
                - sucesso: True se o frame foi capturado, False em caso de erro.
                - frame_redimensionado: Frame com largura <= max_width, ou None se falhou.
        """
        ret, frame = self.cap.read()
        if not ret:
            return False, None
        return True, self._resize(frame)

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        """
        Redimensiona o frame para a largura maxima configurada, mantendo a proporcao.

        Se o frame ja for menor ou igual a max_width, retorna sem alteracao.
        Usa interpolacao INTER_AREA que e a mais adequada para reducao de tamanho
        (produz menos artefatos que INTER_LINEAR ao diminuir a imagem).

        Args:
            frame: Imagem original (array numpy BGR).

        Returns:
            Imagem redimensionada proporcionalmente.
        """
        h, w = frame.shape[:2]

        # Se o frame ja e menor que o limite, nao precisa redimensionar
        if w <= self.max_width:
            return frame

        # Calcula o fator de escala para manter a proporcao (aspect ratio)
        scale = self.max_width / w
        new_w = self.max_width
        new_h = int(h * scale)

        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def get_scale_factor(self, frame: np.ndarray) -> float:
        """
        Calcula o fator de escala entre o frame original e o redimensionado.

        Necessario para converter as coordenadas dos bounding boxes detectados
        no frame reduzido de volta para as coordenadas do frame original.
        Exemplo: se o frame original tem 1280px e o OCR processa a 640px,
        o fator sera 2.0, e todos os pontos dos bboxes serao multiplicados por 2.

        Args:
            frame: Frame original (usado para obter a largura real).

        Returns:
            Fator de escala (float). 1.0 se nao houve redimensionamento.
        """
        h, w = frame.shape[:2]
        if w <= self.max_width:
            return 1.0
        return w / self.max_width

    def release(self):
        """
        Libera o recurso da webcam.

        Deve ser chamado ao encerrar o programa para liberar o dispositivo
        de video e permitir que outros programas o utilizem.
        """
        self.cap.release()
