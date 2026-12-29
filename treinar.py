import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# ==========================================
# 1. Caminhos e classes
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

ARQUIVO_TREINO = ROOT / "dataset" / "train.csv"
ARQUIVO_TESTE = ROOT / "dataset" / "test.csv"
ARQUIVO_MODELO = ROOT / "modelo.pth"

CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


# ==========================================
# 2. Ler CSV
# ==========================================

def carregar_csv(caminho):
    entradas = []
    respostas = []

    with open(caminho, "r", encoding="utf-8") as arquivo:
        leitor = csv.reader(arquivo)
        next(leitor)  # pula o cabeçalho

        for linha in leitor:
            entradas.append([float(valor) for valor in linha[:-1]])
            respostas.append(CLASSES.index(linha[-1].strip().upper()))

    letras = "".join(CLASSES[i] for i in sorted(set(respostas)))
    print(f"{caminho.name} tem as letras: {letras}")

    return (
        torch.tensor(entradas, dtype=torch.float32),
        torch.tensor(respostas, dtype=torch.long)
    )


# ==========================================
# 3. Carregar dados
# ==========================================

X_treino, y_treino = carregar_csv(ARQUIVO_TREINO)
X_teste, y_teste = carregar_csv(ARQUIVO_TESTE)

print("Dados de treinamento:", X_treino.shape)
print("Dados de teste:", X_teste.shape)


# ==========================================
# 4. Criar DataLoader
# ==========================================

loader_treino = DataLoader(
    TensorDataset(X_treino, y_treino),
    batch_size=32,
    shuffle=True
)


# ==========================================
# 5. Criar rede neural
# ==========================================

class RedeNeural(nn.Module):

    def __init__(self):
        super().__init__()

        self.rede = nn.Sequential(
            nn.Linear(63, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, len(CLASSES))
        )

    def forward(self, x):
        return self.rede(x)


modelo = RedeNeural()


# ==========================================
# 6. Configurar treinamento
# ==========================================

funcao_erro = nn.CrossEntropyLoss()
otimizador = torch.optim.Adam(modelo.parameters(), lr=0.001)


# ==========================================
# 7. Treinar
# ==========================================

def precisao(X, y):
    previstas = modelo(X).argmax(dim=1)
    return (previstas == y).float().mean().item() * 100


epocas = 30

for epoca in range(epocas):
    modelo.train()
    erro_total = 0

    for entradas, respostas in loader_treino:
        erro = funcao_erro(modelo(entradas), respostas)
        otimizador.zero_grad()  # zera gradientes
        erro.backward()         # calcula correção
        otimizador.step()       # atualiza pesos
        erro_total += erro.item()

    modelo.eval()
    with torch.no_grad():
        print(
            f"Época {epoca + 1:02d}/{epocas} "
            f"- Erro: {erro_total:.4f} "
            f"- Treino: {precisao(X_treino, y_treino):.2f}% "
            f"- Teste: {precisao(X_teste, y_teste):.2f}%"
        )


# ==========================================
# 8. Salvar modelo
# ==========================================

torch.save(modelo.state_dict(), ARQUIVO_MODELO)

print()
print("Modelo salvo em:")
print(ARQUIVO_MODELO)