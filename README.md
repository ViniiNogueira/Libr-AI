# Libr-AI

Projeto em Python para reconhecimento de sinais de Libras. A aplicação, os dados e os modelos ficam em `app/`; as dependências estão listadas em `requirements.txt`.

## Requisitos

- Python 3.10 ou superior
- Acesso ao PyPI para instalar as dependências

## Instalação no Windows

Execute na raiz do repositório:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Se `python` não estiver no `PATH`, substitua-o pelo caminho completo do executável Python instalado.

## Scripts

Os scripts ficam em `app/scripts/`. Para iniciar o reconhecedor com o ambiente ativado:

```powershell
python .\app\scripts\reconhcer.py
```

Os scripts `gerar_csv.py` e `gerar-test-csv.py` geram dados de landmarks; `treinar.py` treina e salva o modelo em `app/modelo.pth`.

## Estrutura

```text
.
├── app/              # Aplicação, scripts, datasets e modelos
├── .venv/            # Ambiente local, ignorado pelo Git
└── requirements.txt  # Dependências Python
```

O ambiente virtual antigo continua em `Libr-AI/` como cópia local. Ele não deve ser usado no lugar de `.venv`, pois contém caminhos absolutos de outra localização.
