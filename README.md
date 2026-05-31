# chatbot-rag-faq

Projeto simples de chatbot de perguntas frequentes usando RAG com documentos locais, FAISS e modelos gratuitos da Hugging Face.

## O que e RAG?

RAG significa Retrieval-Augmented Generation, ou Geracao Aumentada por Recuperacao.

Em vez de pedir para o modelo responder apenas com o que ele ja aprendeu no treinamento, o sistema primeiro busca informacoes em documentos locais. Depois, ele envia os trechos mais relevantes para um modelo gerador criar a resposta.

Neste projeto, o chatbot responde perguntas sobre turismo no Rio de Janeiro usando arquivos `.txt` da pasta `documentos`.

## Como funciona o fluxo

1. O programa carrega todos os arquivos `.txt` da pasta `documentos`.
2. Os textos sao divididos em paragrafos.
3. Cada paragrafo vira um embedding com o modelo `sentence-transformers/all-MiniLM-L6-v2`.
4. Os embeddings sao colocados em um indice FAISS.
5. O usuario digita uma pergunta no terminal.
6. A pergunta tambem vira um embedding.
7. O FAISS busca os 3 paragrafos mais parecidos com a pergunta.
8. O modelo `google/flan-t5-base` gera uma resposta usando os trechos encontrados.
9. O sistema mostra a resposta e as fontes usadas.

## Como instalar

Use Python 3.10, 3.11, 3.12 ou 3.13. Em alguns ambientes, versoes muito novas do Python podem causar incompatibilidade com bibliotecas de machine learning.

Crie e ative um ambiente virtual, se desejar:

```bash
python -m venv .venv
source .venv/bin/activate
```

Instale as dependencias:

```bash
pip install -r requirements.txt
```

## Como executar

Na pasta do projeto, rode:

```bash
python app.py
```

Para encerrar o chatbot, digite:

```text
sair
```

## Exemplos de perguntas

- Onde fica o Cristo Redentor?
- Qual praia e boa para surfistas?
- Como chegar ao Cristo Redentor?
- O que e a Escadaria Selaron?
- Como chegar ao Pao de Acucar?
- O que visitar na regiao central do Rio?

## Modelos usados

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Geracao de respostas: `google/flan-t5-base`

## Estrutura do projeto

```text
chatbot-rag-faq/
├── app.py
├── requirements.txt
├── README.md
└── documentos/
    ├── turismo_rj.txt
    ├── praias_rj.txt
    └── transporte_rj.txt
```
