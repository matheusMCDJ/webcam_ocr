# Webcam OCR - Deteccao de Texto em Tempo Real

Aplicacao Python que captura video da webcam e realiza reconhecimento optico de caracteres (OCR) em tempo real, exibindo bounding boxes e o texto detectado sobre o video.

Suporta dois backends de OCR:
- **EasyOCR** — motor tradicional com bounding boxes, via GPU AMD (ROCm)
- **Ollama** — modelo de visao local (moondream), sem bounding boxes, via API HTTP

## Demonstracao

Ao executar, uma janela de video e aberta mostrando:
- Retangulos verdes ao redor de cada texto detectado (modo EasyOCR)
- Overlay de texto na parte inferior da tela (modo Ollama)
- Contador de FPS e backend ativo no canto superior esquerdo
- Textos detectados tambem sao impressos no terminal

## Comparativo: EasyOCR vs Ollama

| Caracteristica | EasyOCR | Ollama (moondream) |
|---|---|---|
| **Velocidade** | ~200ms/frame | ~2-5s/frame |
| **Bounding boxes** | Sim (poligonos precisos) | Nao (apenas texto) |
| **Confianca** | Sim (0.0 a 1.0) | Nao disponivel |
| **VRAM** | ~500MB | ~2.4GB |
| **Dependencias** | PyTorch ROCm + EasyOCR | Docker + Ollama |
| **Idiomas** | Configuravel (pt, en, etc.) | Automatico |
| **Offline** | Sim (apos download dos modelos) | Sim (modelo local) |
| **Frame skip recomendado** | 5 | 15+ |

## Pre-requisitos

### Hardware

| Componente | Requisito |
|---|---|
| **Webcam** | Qualquer webcam USB compativel com V4L2 (`/dev/video0`) |
| **GPU** | AMD com suporte ROCm (testado com RX 6400 Navi 24, 4GB VRAM) |
| **RAM** | Minimo 4GB livres (modelos OCR ocupam ~500MB) |

### Software

| Componente | Versao |
|---|---|
| **Sistema Operacional** | Linux (testado em Ubuntu 24.04, kernel 6.17) |
| **Python** | 3.12+ |
| **Driver GPU** | `amdgpu` (incluso no kernel Linux) |
| **ROCm** | Nao requer instalacao system-wide (PyTorch ROCm traz as libs embutidas) |
| **Docker** | Necessario apenas para o backend Ollama |

### Permissoes de GPU

O usuario precisa ter acesso ao dispositivo `/dev/kfd` (interface kernel do ROCm).

Verificar acesso:
```bash
ls -la /dev/kfd
```

Se o acesso for negado, adicionar o usuario ao grupo `render`:
```bash
sudo usermod -aG render $USER
```

**Importante:** Apos adicionar ao grupo, e necessario fazer logout e login novamente (ou reiniciar) para que a alteracao tenha efeito.

## Estrutura do Projeto

```
projeto_ia/
├── main.py              # Ponto de entrada - loop de video + OCR em thread
├── config.py            # Configuracao centralizada (backend, parametros)
├── ocr_engine.py        # Motor EasyOCR (deteccao + reconhecimento com bboxes)
├── ocr_ollama.py        # Motor Ollama (extracao de texto via modelo de visao)
├── video_capture.py     # Captura de webcam e redimensionamento de frames
├── docker-compose.yml   # Setup Docker do Ollama com GPU AMD
├── requirements.txt     # Dependencias Python
└── README.md            # Este arquivo
```

## Instalacao

### 1. Clonar o repositorio

```bash
git clone <url-do-repositorio>
cd projeto_ia
```

### 2. Criar e ativar o ambiente virtual

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Instalar PyTorch com suporte ROCm

O `requirements.txt` instala o PyTorch padrao (CPU/CUDA). Para GPU AMD, reinstale com ROCm:

```bash
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.3
```

### 5. Verificar deteccao da GPU

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0 python3 -c "
import torch
print('GPU disponivel:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Dispositivo:', torch.cuda.get_device_name(0))
"
```

Saida esperada:
```
GPU disponivel: True
Dispositivo: AMD Radeon Graphics
```

### 6. (Opcional) Configurar o backend Ollama

Se quiser usar o Ollama como backend alternativo:

```bash
# Subir o container Ollama com GPU AMD
docker compose up -d

# Baixar o modelo de visao moondream (~2.4GB)
docker exec ollama-amd ollama pull moondream

# Verificar que o modelo esta disponivel
curl http://localhost:11434/api/tags
```

Depois, altere `OCR_BACKEND` em `config.py`:
```python
OCR_BACKEND = "ollama"
```

## Uso

```bash
source .venv/bin/activate
python3 main.py
```

- Aponte a webcam para texto impresso (livro, tela de computador, papel, placa)
- Os textos detectados aparecem na janela de video (bboxes ou overlay, conforme backend)
- Os textos reconhecidos tambem sao impressos no terminal
- Pressione **q** para encerrar

## Configuracao

Todos os parametros estao centralizados em `config.py`:

| Parametro | Default | Descricao |
|---|---|---|
| `OCR_BACKEND` | `"easyocr"` | Backend de OCR: `"easyocr"` ou `"ollama"` |
| `OCR_EVERY_N_FRAMES` | `5` | A cada quantos frames o OCR e executado |
| `WEBCAM_DEVICE` | `0` | Indice da webcam (`/dev/video0`) |
| `WEBCAM_MAX_WIDTH` | `640` | Largura maxima do frame para OCR (pixels) |
| `EASYOCR_LANGUAGES` | `["pt", "en"]` | Idiomas para reconhecimento (EasyOCR) |
| `EASYOCR_CONFIDENCE_THRESHOLD` | `0.3` | Confianca minima para aceitar deteccao |
| `OLLAMA_HOST` | `"http://localhost:11434"` | URL do servidor Ollama |
| `OLLAMA_MODEL` | `"moondream"` | Modelo de visao do Ollama |
| `OLLAMA_TIMEOUT` | `30` | Timeout em segundos para requisicoes ao Ollama |

**Dica:** Para Ollama, aumente `OCR_EVERY_N_FRAMES` para 15 ou mais, pois cada inferencia leva ~2-5 segundos.

## Como Funciona

### Arquitetura

```
Webcam ──> Frame Original ──> Exibicao (cv2.imshow)
                │                     ▲
                │ (a cada N frames)   │ (desenha bboxes/overlay)
                ▼                     │
          Frame Reduzido ──> OCR Engine ──> Resultados
          (640px largura)    (thread)       (bbox, texto, confianca)
                               │
                    ┌──────────┴──────────┐
                    │                     │
               EasyOCR (GPU)        Ollama API
               CRAFT + CRNN        moondream (visao)
               ~200ms/frame        ~2-5s/frame
```

### Motor EasyOCR

O EasyOCR executa duas etapas em sequencia:

1. **Deteccao (CRAFT):** Localiza regioes retangulares onde ha texto na imagem. O modelo CRAFT identifica caracteres individuais e os agrupa em palavras/linhas.

2. **Reconhecimento (CRNN):** Para cada regiao detectada, uma rede neural convolucional-recorrente le o conteudo textual. Suporta portugues e ingles simultaneamente.

### Motor Ollama

O Ollama usa o modelo de visao **moondream** (1.8B parametros):

1. O frame e codificado como JPEG e enviado em base64 para a API `/api/generate`.
2. Um prompt instrui o modelo a extrair todo texto visivel da imagem.
3. O texto retornado e exibido como overlay na parte inferior do video.

### Estrategia de Performance

Como o OCR e significativamente mais lento que a captura de video, o projeto usa estas tecnicas:

- **Frame skipping:** OCR roda apenas a cada N frames, nao em todos.
- **Thread separada:** O OCR roda em background, sem travar a exibicao do video.
- **Cache de resultados:** O ultimo resultado e exibido continuamente ate o proximo ficar pronto.
- **Resolucao reduzida:** Frames sao redimensionados para 640px de largura antes do OCR.

### Compatibilidade GPU AMD (ROCm)

A GPU RX 6400 (Navi 24, arquitetura `gfx1034`) nao e oficialmente suportada pelo ROCm. A compatibilidade e obtida atraves da variavel de ambiente:

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0
```

Isso faz o runtime HIP tratar a GPU como `gfx1030` (Navi 21), que e oficialmente suportada. Esta variavel ja e definida automaticamente no `main.py` antes de qualquer importacao do PyTorch.

## Solucao de Problemas

### GPU nao detectada (`torch.cuda.is_available()` retorna False)

1. Verificar acesso ao `/dev/kfd`:
   ```bash
   ls -la /dev/kfd
   # usuario deve estar no grupo "render"
   ```

2. Verificar se o PyTorch e a versao ROCm:
   ```bash
   python3 -c "import torch; print(torch.__version__)"
   # Deve mostrar algo como "2.9.1+rocm6.3"
   ```

3. Verificar a variavel de ambiente:
   ```bash
   echo $HSA_OVERRIDE_GFX_VERSION
   # Deve ser "10.3.0" para GPUs Navi 24
   ```

### Webcam nao abre

1. Verificar se a webcam esta conectada:
   ```bash
   ls /dev/video*
   ```

2. Verificar permissoes:
   ```bash
   groups | grep video
   # Se nao estiver no grupo: sudo usermod -aG video $USER
   ```

### OCR muito lento

- Aumentar `OCR_EVERY_N_FRAMES` (ex: 10 ou 15)
- Diminuir `WEBCAM_MAX_WIDTH` (ex: 480 ou 320)
- Verificar se a GPU esta sendo usada (e nao CPU)

### Ollama: Nao conecta

1. Verificar se o container esta rodando:
   ```bash
   docker ps | grep ollama-amd
   ```

2. Se nao estiver rodando, subir com docker compose:
   ```bash
   docker compose up -d
   ```

3. Testar conectividade:
   ```bash
   curl http://localhost:11434/api/tags
   ```

### Ollama: Modelo nao encontrado

Baixar o modelo moondream:
```bash
docker exec ollama-amd ollama pull moondream
```

Verificar modelos instalados:
```bash
docker exec ollama-amd ollama list
```

### Ollama: Sem VRAM suficiente

O moondream requer ~2.4GB de VRAM. Se o EasyOCR ja estiver carregado na GPU, pode nao haver espaco. Solucoes:

- Feche outros programas que usam a GPU
- Use apenas um backend por vez
- Considere usar modelos menores se disponiveis

### Aviso "amdgpu.ids: No such file or directory"

Mensagem inofensiva. E apenas um arquivo de identificacao de modelos de GPU que nao afeta o funcionamento. Pode ser ignorado.

## Dependencias

- **[EasyOCR](https://github.com/JaidedAI/EasyOCR)** - Motor de OCR com deteccao (CRAFT) + reconhecimento (CRNN)
- **[OpenCV](https://opencv.org/)** - Captura de video e renderizacao
- **[PyTorch ROCm](https://pytorch.org/)** - Backend de computacao em GPU AMD
- **[NumPy](https://numpy.org/)** - Manipulacao de arrays/imagens
- **[Ollama](https://ollama.com/)** - Runtime local para modelos de IA (opcional, via Docker)
