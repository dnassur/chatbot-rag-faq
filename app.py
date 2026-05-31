from pathlib import Path

from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


PASTA_DOCUMENTOS = Path("documentos")
MODELO_EMBEDDINGS = "sentence-transformers/all-MiniLM-L6-v2"
MODELO_GERACAO = "google/flan-t5-base"


def carregar_documentos():
    """Carrega todos os arquivos .txt da pasta documentos."""
    documentos = []

    for caminho in sorted(PASTA_DOCUMENTOS.glob("*.txt")):
        texto = caminho.read_text(encoding="utf-8")
        documentos.append({"fonte": caminho.name, "texto": texto})

    return documentos


def dividir_em_paragrafos(documentos):
    """Divide os textos em paragrafos e guarda a fonte de cada trecho."""
    trechos = []

    for documento in documentos:
        paragrafos = documento["texto"].split("\n\n")

        for paragrafo in paragrafos:
            paragrafo_limpo = paragrafo.strip()

            if paragrafo_limpo:
                trechos.append(
                    {
                        "fonte": documento["fonte"],
                        "texto": paragrafo_limpo,
                    }
                )

    return trechos


def criar_indice(trechos, modelo_embeddings):
    """Gera embeddings dos trechos e cria o indice FAISS."""
    import faiss

    textos = [trecho["texto"] for trecho in trechos]
    embeddings = modelo_embeddings.encode(textos, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")

    faiss.normalize_L2(embeddings)

    dimensao = embeddings.shape[1]
    indice = faiss.IndexFlatIP(dimensao)
    indice.add(embeddings)

    return indice


def buscar_trechos(pergunta, trechos, modelo_embeddings, indice, quantidade=3):
    """Busca os trechos mais parecidos com a pergunta."""
    import faiss

    embedding_pergunta = modelo_embeddings.encode([pergunta], convert_to_numpy=True)
    embedding_pergunta = embedding_pergunta.astype("float32")
    faiss.normalize_L2(embedding_pergunta)

    distancias, indices = indice.search(embedding_pergunta, quantidade)

    resultados = []
    for posicao in indices[0]:
        resultados.append(trechos[posicao])

    return resultados


def gerar_resposta(pergunta, trechos_encontrados, tokenizer, modelo_geracao):
    """Gera uma resposta usando a pergunta e os trechos recuperados."""
    contexto = "\n\n".join(
        [f"Fonte: {trecho['fonte']}\n{trecho['texto']}" for trecho in trechos_encontrados]
    )

    prompt = f"""
Responda em portugues de forma clara e completa.
Use apenas as informacoes do contexto.
Escreva de 3 a 5 frases.
Quando houver mais de uma opcao, cite as principais sugestoes.
Se a resposta nao estiver no contexto, diga que nao encontrou essa informacao.

Contexto:
{contexto}

Pergunta: {pergunta}
Resposta:
"""

    entrada = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    saida = modelo_geracao.generate(
        **entrada,
        max_new_tokens=250,
        num_beams=4,
        length_penalty=1.5,
        early_stopping=True,
    )

    resposta = tokenizer.decode(saida[0], skip_special_tokens=True).strip()

    pergunta_minuscula = pergunta.lower()
    pergunta_pede_sugestoes = "sugest" in pergunta_minuscula or "turismo" in pergunta_minuscula

    if pergunta_pede_sugestoes:
        for trecho in trechos_encontrados:
            if "sugestoes de turismo" in trecho["texto"].lower():
                return trecho["texto"]

    if len(resposta.split()) < 8:
        sugestoes = [trecho["texto"].split(".")[0] for trecho in trechos_encontrados]
        resposta = "Algumas sugestoes sao:\n"
        resposta += "\n".join([f"- {sugestao}." for sugestao in sugestoes])

    return resposta


def mostrar_fontes(trechos_encontrados):
    """Mostra os arquivos e trechos usados para montar a resposta."""
    print("\nFontes usadas:")

    for numero, trecho in enumerate(trechos_encontrados, start=1):
        print(f"\n[{numero}] {trecho['fonte']}")
        print(trecho["texto"])


def main():
    print("Carregando documentos...")
    documentos = carregar_documentos()

    if not documentos:
        print("Nenhum arquivo .txt foi encontrado na pasta documentos.")
        return

    trechos = dividir_em_paragrafos(documentos)

    print("Carregando modelo gerador de respostas...")
    tokenizer = AutoTokenizer.from_pretrained(MODELO_GERACAO)
    modelo_geracao = AutoModelForSeq2SeqLM.from_pretrained(MODELO_GERACAO)

    print("Carregando modelo de embeddings...")
    modelo_embeddings = SentenceTransformer(MODELO_EMBEDDINGS)

    print("Criando indice FAISS...")
    indice = criar_indice(trechos, modelo_embeddings)

    print("\nChatbot RAG de Turismo no Rio de Janeiro")
    print('Digite sua pergunta ou "sair" para encerrar.')

    while True:
        pergunta = input("\nPergunta: ").strip()

        if pergunta.lower() == "sair":
            print("Encerrando o chatbot. Ate mais!")
            break

        if not pergunta:
            print("Digite uma pergunta valida.")
            continue

        trechos_encontrados = buscar_trechos(
            pergunta, trechos, modelo_embeddings, indice, quantidade=3
        )
        resposta = gerar_resposta(
            pergunta, trechos_encontrados, tokenizer, modelo_geracao
        )

        print("\nResposta:")
        print(resposta)
        mostrar_fontes(trechos_encontrados)


if __name__ == "__main__":
    main()
