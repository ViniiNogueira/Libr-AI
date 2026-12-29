import time
from pathlib import Path

import cv2
import mediapipe as mp
import torch
import torch.nn as nn
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
MODELO_HAND = ROOT.parent / "models" / "hand_landmarker.task" #caminho que leva pro modelo (q ja foi treinado)
MODELO_IA = ROOT.parent / "modelo.pth" # a nossa IA, salva pelo treinar.py

CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# Pares de pontos que formam o esqueleto da mão
CONEXOES = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # polegar
    (0, 5), (5, 6), (6, 7), (7, 8),          # indicador
    (5, 9), (9, 10), (10, 11), (11, 12),     # médio
    (9, 13), (13, 14), (14, 15), (15, 16),   # anelar
    (13, 17), (17, 18), (18, 19), (19, 20),  # mindinho
    (0, 17),                                 # palma
]


# Mesma rede usada no treinamento
class RedeNeural(nn.Module):
    def __init__(self):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(63, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, len(CLASSES)),
        )

    def forward(self, x):
        return self.rede(x)


# Precisa ser igual à normalização usada para criar o CSV
def normalizar(mao):
    pulso = mao[0]
    entrada = []
    for p in mao:
        entrada.extend([p.x - pulso.x, p.y - pulso.y, p.z - pulso.z])
    return entrada


modelo = RedeNeural()
modelo.load_state_dict(torch.load(MODELO_IA, map_location="cpu", weights_only=True))
modelo.eval()

# base_options=mp_python.BaseOptions -> fala qual modelo usar

# running_mode=vision.RunningMode.VIDEO ->  Em um vídeo, um frame é quase igual ao anterior, a mão 
# mudou só um pouquinho de lugar. Nesse modo o MediaPipe lembra onde a mão estava no frame passado 
# e procura perto dali, em vez de varrer a imagem inteira de novo. Por isso é mais rápido e a mão treme menos na tela 
# se fosse no modo foto cada frame seria como uma foto independente(a mao treme mais)

# num_hands=2 -> fala qual o numero de maos maximo

opcoes = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=str(MODELO_HAND)),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

camera = cv2.VideoCapture(0)

"""
with garante que ele seja fechado sozinho ao sair do bloco, liberando a memória.
cria o detector 
""" 

tempo_anterior = time.perf_counter() # para contador de fps

with vision.HandLandmarker.create_from_options(opcoes) as detector:

    while True:
        sucesso, frame = camera.read()
        if not sucesso:
            break

        frame = cv2.flip(frame, 1) 

        # O OpenCV entrega as cores em ordem BGR, e o MediaPipe espera RGB, então tivemos q converter.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # No modo VIDEO o timestamp precisa sempre crescer
        timestamp_ms = int(time.perf_counter() * 1000)
        resultado = detector.detect_for_video(imagem, timestamp_ms)


#        frame.shape dá altura, largura e canais (o _ descarta os canais).
#        
#        resultado.hand_landmarks é uma lista com uma entrada por mão detectada, e cada mao tem os 
#        21 pontos. Se não houver mão, a lista vem vazia e o for nem roda.
#        
#        Cada ponto p traz p.x e p.y normalizados entre 0 e 1 (proporção da imagem). Multiplicar    
#        por largura e altura converte para pixels, e o int arredonda, já que pixel é número     
#        inteiro.

        altura, largura, _ = frame.shape

#       Faz o desenho para a quantidade que tiver
        for mao in resultado.hand_landmarks:
            # Coordenadas vêm de 0 a 1; converte para pixels
            pontos = [(int(p.x * largura), int(p.y * altura)) for p in mao]

            for a, b in CONEXOES:
                cv2.line(frame, pontos[a], pontos[b], (128,0,128), 2)
            for ponto in pontos:
                cv2.circle(frame, ponto, 6, (255, 0, 0), -1)

            # IA faz a previsão da letra
            entrada = torch.tensor([normalizar(mao)], dtype=torch.float32)
            with torch.no_grad():
                classe = modelo(entrada).argmax(dim=1).item()

            x, y = pontos[0]  # pulso
            cv2.putText(frame, f"Letra: {CLASSES[classe]}", (x - 60, y + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            
    

        # FPS = 1 dividido pelo tempo que passou desde o frame anterior
        tempo_atual = time.perf_counter()
        fps = 1 / (tempo_atual - tempo_anterior)
        tempo_anterior = tempo_atual

        cv2.putText(frame, f"FPS: {fps:.1f}".replace(".", ","), (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Libr-AI", frame)

        if cv2.waitKey(1) & 0xFF == ord("x"):
            break
        if cv2.getWindowProperty("Libr-AI", cv2.WND_PROP_VISIBLE) < 1:
            break

camera.release()
cv2.destroyAllWindows()