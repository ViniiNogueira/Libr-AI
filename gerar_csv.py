import csv
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


# ==========================================
# 1. Caminhos
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "dataset" / "train"
MODELO = ROOT / "models" / "hand_landmarker.task"
CSV_SAIDA = ROOT / "dataset" / "landmarks.csv"


# ==========================================
# 2. Configurar o MediaPipe
# ==========================================

base_options = mp_python.BaseOptions(
    model_asset_path=str(MODELO)
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

landmarker = vision.HandLandmarker.create_from_options(options)


# ==========================================
# 3. Criar CSV
# ==========================================

cabecalho = []

for i in range(21):
    cabecalho.append(f"x{i}")
    cabecalho.append(f"y{i}")
    cabecalho.append(f"z{i}")

cabecalho.append("classe")


with open(CSV_SAIDA, "w", newline="", encoding="utf-8") as arquivo:

    escritor = csv.writer(arquivo)

    escritor.writerow(cabecalho)

    total = 0
    processadas = 0
    sem_mao = 0


    # ==========================================
    # 4. Percorrer A, B e C
    # ==========================================

    for classe in [
    "A", "B", "C", "D", "E", "F", "G",
    "H", "I", "J", "K", "L", "M", "N",
    "O", "P", "Q", "R", "S", "T", "U",
    "V", "W", "X", "Y"]:

        pasta = DATASET / classe

        imagens = list(pasta.glob("*.jpg"))
        imagens += list(pasta.glob("*.jpeg"))
        imagens += list(pasta.glob("*.png"))

        print()
        print(f"Classe {classe}: {len(imagens)} imagens")


        for caminho in imagens:

            total += 1

            # ----------------------------------
            # Ler imagem
            # ----------------------------------

            imagem = cv2.imread(str(caminho))

            if imagem is None:
                print(f"Erro ao abrir: {caminho}")
                continue


            # ----------------------------------
            # BGR → RGB
            # ----------------------------------

            imagem_rgb = cv2.cvtColor(
                imagem,
                cv2.COLOR_BGR2RGB
            )


            # ----------------------------------
            # Transformar para MediaPipe
            # ----------------------------------

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=imagem_rgb
            )


            # ----------------------------------
            # Detectar mão
            # ----------------------------------

            resultado = landmarker.detect(mp_image)


            # ----------------------------------
            # Verificar se encontrou uma mão
            # ----------------------------------

            if not resultado.hand_landmarks:

                sem_mao += 1

                print(
                    f"[SEM MÃO] {caminho.name}"
                )

                continue


            # ----------------------------------
            # Pegar primeira mão
            # ----------------------------------

            pontos = resultado.hand_landmarks[0]


            # ----------------------------------
            # Normalizar em relação ao pulso
            # ----------------------------------

            pulso = pontos[0]

            linha = []


            for ponto in pontos:

                x = ponto.x - pulso.x
                y = ponto.y - pulso.y
                z = ponto.z - pulso.z

                linha.extend([
                    x,
                    y,
                    z
                ])


            # ----------------------------------
            # Adicionar classe
            # ----------------------------------

            linha.append(classe)


            # ----------------------------------
            # Salvar no CSV
            # ----------------------------------

            escritor.writerow(linha)

            processadas += 1


            if processadas % 100 == 0:

                print(
                    f"Processadas: {processadas}"
                )


# ==========================================
# 5. Finalizar
# ==========================================

landmarker.close()

print()
print("==============================")
print("      PROCESSAMENTO FINAL")
print("==============================")

print(f"Imagens encontradas: {total}")
print(f"Imagens processadas: {processadas}")
print(f"Imagens sem mão: {sem_mao}")
print(f"CSV salvo em: {CSV_SAIDA}")