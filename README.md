# Desafio de Projeto — Detecção de Objetos com YOLO26

Desafio de projeto da Formação IoT Specialist (DIO), dividido em dois problemas: detecção de objetos em imagem estática e detecção em tempo real via webcam com retorno por voz.

## Tecnologias utilizadas

| Tecnologia | Função no projeto |
|---|---|
| Python | Linguagem principal |
| Google Colab | Ambiente de execução (notebook + acesso à webcam via JavaScript) |
| Ultralytics YOLO26 | Rede neural de detecção de objetos (modelo `yolo26n.pt`, pré-treinado no dataset COCO) |
| OpenCV (`cv2`) | Manipulação e conversão de imagens/frames |
| Matplotlib | Visualização das imagens com as detecções |
| gTTS (Google Text-to-Speech) | Conversão de texto em áudio (TTS) |

---

## Problema A — Detecção Simples com YOLO

**Objetivo:** carregar uma rede YOLO pré-treinada e realizar detecção de objetos em uma imagem estática, exibindo o resultado visualmente com as bounding boxes.

### Estrutura

| Passo | Descrição |
|---|---|
| 1 — Instalação da biblioteca | Instala o pacote `ultralytics`, que fornece a API para carregar e rodar modelos YOLO |
| 2 — Verificação do ambiente | Confirma se o ambiente está configurado corretamente (PyTorch, GPU disponível, versões) |
| 3 — Carregamento do modelo e inferência | Carrega o modelo pré-treinado `yolo26n.pt` (nano, treinado no dataset COCO com 80 classes) e executa a detecção em uma imagem de teste |
| 4 — Visualização do resultado | Exibe a imagem original com as bounding boxes desenhadas, mostrando as classes detectadas e seus respectivos níveis de confiança |

### Resultado obtido

Detecção de **4 pessoas e 1 ônibus** na imagem de teste (`bus.jpg`, imagem de referência da Ultralytics), com visualização gráfica das caixas delimitadoras sobre os objetos identificados.

```python
!pip install ultralytics
```

```python
from ultralytics import YOLO
import ultralytics
ultralytics.checks()
```

```python
# Carrega o modelo YOLO26 nano (leve, ideal pra testes)
model = YOLO("yolo26n.pt")  # baixa automaticamente na primeira execução

# Roda a detecção numa imagem de referência conhecida
results = model("https://ultralytics.com/images/bus.jpg", conf=0.25)
```

```python
import matplotlib.pyplot as plt

# Gera a imagem com as caixas desenhadas (formato BGR do OpenCV)
img_com_boxes = results[0].plot()

# Converte BGR -> RGB pra exibir corretamente com matplotlib
img_com_boxes_rgb = img_com_boxes[..., ::-1]

# Exibe
plt.figure(figsize=(10, 8))
plt.imshow(img_com_boxes_rgb)
plt.axis("off")
plt.title("Detecção YOLO26 - Problema A")
plt.show()
```

---

## Problema B — Detecção de Objetos via Webcam com Retorno de Voz

**Objetivo:** capturar imagens em tempo real pela webcam, detectar objetos com a rede YOLO26 e comunicar o resultado por voz, simulando um assistente de detecção de objetos.

### Bloco 1 — Captura de Webcam no Colab

Como o Google Colab roda na nuvem, o acesso à webcam é feito via JavaScript executado no navegador do usuário, com o resultado sendo repassado de volta ao Python.

| Passo | Descrição |
|---|---|
| 1 — Dependências para captura de vídeo | Importa as bibliotecas necessárias para fazer a ponte entre o navegador (JavaScript) e o Python no Colab |
| 2 — Função JavaScript de acesso à câmera | Cria o código JS que solicita permissão e acessa a câmera do navegador do usuário, exibindo um botão para capturar a foto |
| 3 — Função Python de captura de frame | Recebe o frame enviado pelo JavaScript (base64) e converte para um array numpy no formato do OpenCV (BGR) |
| 4 — Teste de captura de frame único | Valida se a câmera está funcionando corretamente, capturando uma única foto de teste |

```python
# Bibliotecas para a ponte JavaScript <-> Python no Colab
from IPython.display import display, Javascript
from google.colab.output import eval_js
from base64 import b64decode

# Bibliotecas para manipulação de imagem
import numpy as np
import cv2
from PIL import Image
import io
```

```python
def js_capturar_foto():
    js = Javascript('''
        async function capturarFoto() {
            const div = document.createElement('div');
            const video = document.createElement('video');
            video.style.display = 'block';
            const stream = await navigator.mediaDevices.getUserMedia({video: true});

            document.body.appendChild(div);
            div.appendChild(video);
            video.srcObject = stream;
            await video.play();

            // Ajusta o tamanho do preview
            google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);

            // Cria um botão para capturar a foto
            const botao = document.createElement('button');
            botao.textContent = 'Capturar foto';
            div.appendChild(botao);

            // Espera o clique no botão
            await new Promise((resolve) => botao.onclick = resolve);

            // Captura o frame atual do vídeo num canvas
            const canvas = document.createElement('canvas');
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            canvas.getContext('2d').drawImage(video, 0, 0);

            // Para o stream da câmera
            stream.getVideoTracks()[0].stop();
            div.remove();

            // Retorna a imagem em base64 (formato JPEG)
            return canvas.toDataURL('image/jpeg', 0.8);
        }
    ''')
    display(js)
```

```python
def capturar_frame_webcam():
    # Executa a função JS definida no Passo 2 e aguarda o retorno (string base64)
    js_capturar_foto()
    dados_base64 = eval_js('capturarFoto()')

    # Remove o cabeçalho da string base64 (ex: "data:image/jpeg;base64,")
    cabecalho, dados = dados_base64.split(',', 1)
    dados_bytes = b64decode(dados)

    # Converte os bytes em imagem utilizável (formato OpenCV - array numpy BGR)
    imagem_pil = Image.open(io.BytesIO(dados_bytes))
    imagem_array = np.array(imagem_pil)
    imagem_bgr = cv2.cvtColor(imagem_array, cv2.COLOR_RGB2BGR)

    return imagem_bgr
```

```python
import matplotlib.pyplot as plt

# Chama a função de captura (vai pedir permissão de câmera e mostrar o botão)
frame_teste = capturar_frame_webcam()

# Exibe o frame capturado pra confirmar que funcionou
plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(frame_teste, cv2.COLOR_BGR2RGB))  # converte BGR -> RGB pra exibir certo
plt.axis("off")
plt.title("Frame capturado da webcam")
plt.show()

print("Formato da imagem capturada:", frame_teste.shape)
```

### Bloco 2 — Detecção no Frame Capturado

| Passo | Descrição |
|---|---|
| 5 — Inferência do YOLO26 no frame | Roda o modelo de detecção sobre o frame capturado pela webcam |
| 6 — Extração da classe de maior confiança | Identifica o objeto detectado com maior nível de confiança, extraindo seu nome em texto legível |
| 7 — Visualização da detecção | Exibe o frame com a bounding box desenhada, para validação visual do resultado |

```python
# Roda a detecção no frame capturado da webcam (frame_teste do Passo 4)
results = model(frame_teste, conf=0.25)
```

```python
def extrair_objeto_principal(results, model):
    boxes = results[0].boxes

    if len(boxes) == 0:
        return None, None  # nenhum objeto detectado

    # Pega o índice da detecção com maior confiança
    indice_maior_conf = boxes.conf.argmax().item()

    classe_id = int(boxes.cls[indice_maior_conf])
    nome_classe = model.names[classe_id]
    confianca = float(boxes.conf[indice_maior_conf])

    return nome_classe, confianca

# Testa a função com o resultado do Passo 5
nome_objeto, confianca = extrair_objeto_principal(results, model)

if nome_objeto:
    print(f"Objeto principal detectado: {nome_objeto} ({confianca:.2%} de confiança)")
else:
    print("Nenhum objeto detectado.")
```

```python
# Gera o frame com a bounding box desenhada
frame_com_deteccao = results[0].plot()

# Converte BGR -> RGB pra exibir corretamente com matplotlib
frame_com_deteccao_rgb = cv2.cvtColor(frame_com_deteccao, cv2.COLOR_BGR2RGB)

# Exibe
plt.figure(figsize=(8, 6))
plt.imshow(frame_com_deteccao_rgb)
plt.axis("off")
plt.title(f"Detecção: {nome_objeto} ({confianca:.2%})")
plt.show()
```

### Bloco 3 — Conversão de Texto em Voz (TTS)

| Passo | Descrição |
|---|---|
| 8 — Instalação da biblioteca de TTS | Instala o `gTTS`, que converte texto em áudio falado |
| 9 — Função de geração de áudio | Recebe o nome do objeto detectado (traduzido para português) e gera um arquivo `.mp3` |
| 10 — Reprodução do áudio no Colab | Reproduz o áudio gerado diretamente no notebook |

O `gTTS` foi escolhido em vez do `pyttsx3` por não depender de drivers de áudio locais do sistema operacional — funciona via API do Google, o que se encaixa melhor no ambiente do Colab (máquina virtual Linux sem motor de voz configurado por padrão).

```python
!pip install gTTS
```

```python
from gtts import gTTS
from IPython.display import Audio

# Dicionário de tradução das classes mais comuns do COCO (pode expandir depois)
traducao_classes = {
    "person": "pessoa",
    "bicycle": "bicicleta",
    "car": "carro",
    "motorcycle": "moto",
    "bus": "ônibus",
    "traffic light": "semáforo",
    "fire hydrant": "hidrante",
    "stop sign": "placa de pare",
    "bench": "banco",
    "backpack": "mochila",
    "chair": "cadeira",
    "couch": "sofá",
    "bottle": "garrafa",
    "cup": "copo",
    "cell phone": "celular",
    "laptop": "notebook",
    "dog": "cachorro",
    "cat": "gato",
    "door": "porta",
}

def gerar_audio_deteccao(nome_objeto, confianca, caminho_saida="deteccao.mp3"):
    if nome_objeto is None:
        texto = "Nenhum objeto foi detectado."
    else:
        nome_pt = traducao_classes.get(nome_objeto, nome_objeto)  # usa tradução, ou mantém original se não achar
        texto = f"Objeto detectado: {nome_pt}."

    tts = gTTS(text=texto, lang="pt-br")
    tts.save(caminho_saida)

    return caminho_saida, texto

# Testa a função com a detecção do Passo 6
caminho_audio, texto_gerado = gerar_audio_deteccao(nome_objeto, confianca)
print(f"Texto gerado: '{texto_gerado}'")
print(f"Áudio salvo em: {caminho_audio}")
```

```python
from IPython.display import Audio, display

# Reproduz o áudio gerado no Passo 9
display(Audio(caminho_audio, autoplay=True))
```

### Bloco 4 — Integração Completa

| Passo | Descrição |
|---|---|
| 11 — União do pipeline | Combina captura, detecção, extração e fala em uma única função automatizada |
| 12 — Teste do fluxo completo | Executa o processo integral: captura da imagem → detecção do objeto → anúncio por voz do que foi identificado |

```python
def assistente_deteccao_objetos():
    # 1. Captura o frame da webcam (Passos 3 e 4)
    frame = capturar_frame_webcam()

    # 2. Roda a detecção do YOLO26 (Passo 5)
    results = model(frame, conf=0.25)

    # 3. Extrai o objeto de maior confiança (Passo 6)
    nome_objeto, confianca = extrair_objeto_principal(results, model)

    # 4. Visualiza o frame com a detecção (Passo 7)
    frame_com_deteccao = results[0].plot()
    frame_com_deteccao_rgb = cv2.cvtColor(frame_com_deteccao, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(8, 6))
    plt.imshow(frame_com_deteccao_rgb)
    plt.axis("off")
    titulo = f"{nome_objeto} ({confianca:.2%})" if nome_objeto else "Nenhum objeto detectado"
    plt.title(titulo)
    plt.show()

    # 5. Gera o áudio da detecção (Passo 9)
    caminho_audio, texto_gerado = gerar_audio_deteccao(nome_objeto, confianca)
    print(f"🔊 {texto_gerado}")

    # 6. Reproduz o áudio (Passo 10)
    display(Audio(caminho_audio, autoplay=True))

    return nome_objeto, confianca
```

```python
# Executa o pipeline completo: captura -> detecção -> fala
objeto_detectado, nivel_confianca = assistente_deteccao_objetos()
```

---

## Como executar

1. Abra o notebook no [Google Colab](https://colab.research.google.com/).
2. (Opcional) Ative a GPU em `Ambiente de execução > Alterar tipo de ambiente de execução > GPU (T4)`.
3. Execute as células do **Problema A** em ordem, do Passo 1 ao 4.
4. Execute as células do **Problema B** em ordem, do Bloco 1 ao Bloco 4.
5. No Passo 4 do Bloco 1 (e no Passo 12 do Bloco 4), o navegador solicitará permissão de acesso à câmera — conceda a permissão e clique no botão **"Capturar foto"** quando o preview aparecer.

## Observações técnicas

- O modelo utilizado é o `yolo26n.pt` (versão *nano*), treinado no dataset **COCO** (80 classes de objetos comuns). Objetos fora desse conjunto de classes não são reconhecidos.
- A captura de webcam depende do navegador (via JavaScript) e não do Colab em si — funciona com a câmera embutida do notebook, uma webcam USB, ou a câmera de um celular/tablet acessando o Colab pelo navegador.
- O dicionário de tradução de classes (Passo 9) cobre as classes mais comuns; classes do COCO não mapeadas são faladas em inglês como fallback.

## Possível evolução (não implementada)

- **Bloco 5 — Entrada por voz (STT):** captura de áudio do microfone e transcrição via `speech_recognition`, permitindo acionar a detecção por comando de voz em vez de clique no botão.

## Conclusão

Este desafio permitiu explorar, de forma prática e incremental, o ciclo completo de um sistema de visão computacional: da inferência de uma rede neural pré-treinada em uma imagem estática (Problema A) até a integração com captura de vídeo em tempo real e conversão de texto em voz (Problema B).

A divisão em passos pequenos e testáveis isoladamente — carregar o modelo, capturar o frame, extrair a classe detectada, gerar e reproduzir o áudio — se mostrou essencial para identificar e corrigir problemas específicos de cada etapa (como a ausência de detecções em uma imagem particular, tratada separadamente da lógica geral do pipeline) antes de consolidá-las na função de integração final.

Como próximos passos, o projeto pode evoluir para reconhecimento contínuo em vídeo (em vez de captura sob demanda) e para o Bloco 5 opcional de reconhecimento de fala (STT), permitindo interação por comando de voz.
