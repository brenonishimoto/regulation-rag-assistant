# Regulation RAG Assistant

[![CI](https://github.com/brenonishimoto/regulation-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/brenonishimoto/regulation-rag-assistant/actions/workflows/ci.yml)

[🇺🇸 English](README.md) | 🇧🇷 **Português (BR)**

Assistente de análise de **editais, regulamentos e contratos em PDF** construído com **RAG Híbrido (Busca Vetorial + BM25 via RRF)**, **Reranking Neural (Cross-Encoder)** e **Citações Estruturadas com Alucinação Zero** usando **Gemini 3.8 Flash**.

Toda resposta factual exige evidência explícita contendo o **nome do arquivo**, **número da página** e o **trecho literal (`quote`)**. Quando a informação não consta nos documentos indexados, o sistema recusa explicitamente a resposta (`found_in_context: false`, `citations: []`).

---

## Arquitetura

### Fluxo em Mermaid

```mermaid
flowchart LR
    subgraph Ingest ["1. Pipeline de Ingestão (POST /ingest)"]
        PDF["PDFs (data/pdfs ou upload)"] --> Loader["PyMuPDF Loader\n(página a página)"]
        Loader --> Chunker["TextChunker\n(overlap + UUIDv5)"]
        Chunker --> E5Doc["multilingual-e5-small\n('passage: ')"]
        E5Doc --> Qdrant[("Qdrant Local\n(storage/qdrant)")]
        Chunker --> BM25[("Índice BM25 JSON\n(storage/bm25_index.json)")]
    end

    subgraph Query ["2. Pipeline de Consulta (POST /query)"]
        Q["Pergunta + filtro opcional (doc_name)"] --> E5Q["multilingual-e5-small\n('query: ')"]
        E5Q --> Vec["Busca Vetorial\n(Qdrant Top-K)"]
        Q --> Lex["Busca Lexical\n(BM25 Top-K)"]
        Vec --> RRF["Reciprocal Rank Fusion\n(RRF)"]
        Lex --> RRF
        RRF --> Rerank["Cross-Encoder Reranker\n(mmarco-mMiniLMv2)"]
        Rerank --> Gate{"Passou no limiar?"}
        Gate -- "Não" --> Refuse["Recusa Explícita Pré-LLM\n(custo zero)"]
        Gate -- "Sim" --> Gemini["Gemini 3.8 Flash\n(Structured Output JSON)"]
        Gemini --> Verify["Verificação de Fontes\n& Validação Pydantic"]
    end
```

### Fluxo em Texto

```text
[PDFs] -> PyMuPDF (doc_name, page) -> TextChunker (800 chars, overlap 150)
                                           |
                       +-------------------+-------------------+
                       v                                       v
           Qdrant Local (E5 Cosine)                 BM25 Index (JSON, multilíngue)
                       |                                       |
                       +-------------------+-------------------+
                                           v
                        Reciprocal Rank Fusion (RRF, k=60)
                                           v
                    Cross-Encoder Reranker (Top-15 -> Top-5)
                                           v
              Gemini 3.8 Flash (temperature=0.0, response_schema=RAGResponse)
                                           v
           Verificação de Citações (document, page, quote) -> Resposta JSON
```

---

## Stack Técnica

| Camada | Tecnologia | Papel no Sistema |
| :--- | :--- | :--- |
| **Linguagem** | Python 3.11+ | Código modular e tipado sem frameworks pesados |
| **Extração de PDF** | `pymupdf` | Extração página a página preservando `doc_name` e `page_number` |
| **Embeddings (Multilíngue)** | `intfloat/multilingual-e5-small` | Representação semântica com prefixos assimétricos (`passage:` / `query:`) |
| **Busca Vetorial** | `qdrant-client` (local em disco) | Armazenamento vetorial com filtro exato por `doc_name` |
| **Busca Lexical** | `rank-bm25` | Correspondência exata de artigos, siglas, números de lei e cláusulas |
| **Fusão** | Reciprocal Rank Fusion (RRF) | Combina rankings vetorial e lexical de forma robusta a escalas diferentes |
| **Reranker** | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Reordenação neural par-a-par `(pergunta, trecho)` + limiar de corte |
| **LLM + Schema** | `google-genai` (`gemini-3.8-flash`) + `pydantic` | Saída JSON estrita (`response_schema`) com citações obrigatórias |
| **API** | `fastapi` + `uvicorn` | Endpoints `/health`, `/ingest` e `/query` com telemetria de latência |
| **Qualidade** | `pytest`, `httpx`, `ruff` | Testes unitários, testes de API com mocks e linting |

---

## Estrutura de Pastas

```text
regulation-rag-assistant/
├── .env.example                 # Template de variáveis de ambiente
├── .gitignore                   # Ignora .env, data/, storage/ e caches
├── pyproject.toml               # Configuração de pytest e ruff
├── requirements.txt             # Dependências do projeto
├── README.md                    # Documentação principal (Inglês)
├── README.pt-BR.md              # Documentação em Português (PT-BR)
├── data/
│   └── pdfs/                    # Coloque aqui seus PDFs locais (ignorado pelo Git)
├── storage/                     # Índices locais Qdrant e BM25 (ignorado pelo Git)
├── src/
│   ├── config.py                # Settings (pydantic-settings) e logging estruturado
│   ├── ingestion/
│   │   ├── loader.py            # Extração página a página com PyMuPDF
│   │   ├── chunker.py           # Chunking recursivo com overlap e UUIDv5 determinístico
│   │   └── pipeline.py          # Orquestração idempotente (PDF -> Qdrant + BM25)
│   ├── retrieval/
│   │   ├── hybrid_search.py     # Qdrant + BM25 + RRF + EmbeddingModel E5
│   │   └── reranker.py          # Cross-Encoder reranker + threshold de relevância
│   ├── generation/
│   │   ├── schemas.py           # Contratos Pydantic (RAGResponse, Citation, DTOs)
│   │   └── rag_chain.py         # Prompt estrito, Gemini Structured Output e guardrails
│   ├── api/
│   │   └── main.py              # Aplicação FastAPI (/health, /ingest, /query)
│   └── cli.py                   # Modo chat interativo no terminal (`python -m src.cli start`)
└── tests/
    ├── test_chunker.py          # Testes do chunker, overlap e metadados
    ├── test_hybrid_search.py    # Testes do BM25, RRF, filtro por doc e reranker
    ├── test_schemas.py          # Testes de validação Pydantic e guardrails anti-alucinação
    ├── test_api.py              # Testes de integração dos endpoints com mocks
    └── test_cli.py              # Testes unitários do modo chat interativo (CLI)
```

---

## Como Configurar e Rodar

### 1. Criar e ativar o ambiente virtual (`.venv`)

Primeiro, crie o ambiente virtual isolado na raiz do projeto:

```bash
python -m venv .venv
```

Em seguida, ative o ambiente conforme o seu terminal:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
  > Caso o PowerShell bloqueie a execução de scripts, execute uma vez: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`
- **Windows (Prompt de Comando / CMD):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **Windows (Git Bash):**
  ```bash
  source .venv/Scripts/activate
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

Quando ativado, o terminal exibirá o prefixo `(.venv)`. Para sair do ambiente depois, basta rodar `deactivate`.

### 2. Instalar as dependências

Com a `.venv` ativada, instale os pacotes do projeto:

```bash
pip install -r requirements.txt
```

### 3. Configurar variáveis de ambiente

Copie `.env.example` para `.env` e preencha sua `GEMINI_API_KEY` gerada no [Google AI Studio](https://aistudio.google.com/apikey):

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**Linux / macOS / Git Bash:**
```bash
cp .env.example .env
```

> Nunca versione o arquivo `.env` nem chaves de API. O `.gitignore` já protege `.env`, `data/` e `storage/`.

### 4. Escolher como executar

#### Opção A — Modo Chat Interativo (Recomendado para uso direto)

Coloque seus PDFs em `data/pdfs/` (ou informe qualquer caminho de arquivo dentro do chat) e inicie o modo interativo com um único comando:

```bash
python -m src.cli start
```

Ou abra um PDF específico diretamente:

```bash
python -m src.cli start --doc edital_pregao_01_2026.pdf
```

**Como funciona o modo chat:**
1. Lista todos os PDFs em `data/pdfs/` e documentos já indexados (indicando o status de cada um).
2. Você escolhe o PDF pelo número (ou `0` para pesquisar em todos os documentos, ou `P` para informar o caminho de outro PDF). PDFs ainda não indexados são indexados automaticamente na hora.
3. O terminal entra direto no prompt `You >` para você apenas digitar as perguntas e receber respostas fundamentadas com citações e latência formatadas.
4. Comandos disponíveis dentro do chat: `/switch` (trocar de PDF), `/ingest` (indexar novos PDFs), `/docs` (listar documentos indexados), `/help` e `/exit`.

#### Opção B — Servidor REST API (FastAPI + Swagger UI)

Caso prefira integrar via HTTP ou usar a interface Swagger, o modo API continua funcionando normalmente:

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

A documentação interativa Swagger fica disponível em `http://localhost:8000/docs`.

> **Nota:** o Qdrant em modo local usa lock exclusivo na pasta `storage/qdrant`, portanto rode o modo chat CLI ou o servidor Uvicorn por vez.

---

## Exemplos de Uso da API

### 1. Verificar saúde do sistema (`GET /health`)

```bash
curl http://localhost:8000/health
```

### 2. Indexar PDFs (`POST /ingest`)

**Opção A — Upload direto de um ou mais PDFs:**
```bash
curl -X POST http://localhost:8000/ingest \
  -F "files=@data/pdfs/edital_pregao_01_2026.pdf"
```

**Opção B — Indexar todos os PDFs da pasta `data/pdfs/`:**
```bash
curl -X POST http://localhost:8000/ingest
```

### 3. Consultar documentos (`POST /query`)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Qual o prazo para interposição de recurso administrativo e qual o percentual de multa moratória?",
    "doc_name": "edital_pregao_01_2026.pdf"
  }'
```

#### Exemplo real de JSON retornado (informação encontrada)

```json
{
  "answer": "O prazo para interposição de recurso administrativo é de 3 (três) dias úteis a partir da intimação do ato, e a multa moratória prevista em caso de atraso injustificado é de 0,5% por dia de atraso sobre o valor da parcela inadimplida.",
  "found_in_context": true,
  "confidence": "high",
  "citations": [
    {
      "document": "edital_pregao_01_2026.pdf",
      "page": 14,
      "quote": "14.2. Declarado o vencedor, qualquer licitante poderá manifestar intenção de recorrer, sendo-lhe concedido o prazo de 3 (três) dias úteis para apresentação das razões do recurso administrativo."
    },
    {
      "document": "edital_pregao_01_2026.pdf",
      "page": 21,
      "quote": "21.3.1. Multa moratória de 0,5% (cinco décimos por cento) por dia de atraso injustificado sobre o valor da parcela inadimplida, até o limite de 30 (trinta) dias."
    }
  ],
  "retrieved_chunks_count": 5,
  "latency": {
    "retrieval_ms": 28.45,
    "rerank_ms": 142.18,
    "generation_ms": 815.62,
    "total_ms": 986.25
  }
}
```

#### Exemplo real de JSON retornado (recusa explícita — informação ausente)

```json
{
  "answer": "The requested information was not found in the provided documents. I cannot answer reliably without explicit evidence in the retrieved context.",
  "found_in_context": false,
  "confidence": "low",
  "citations": [],
  "retrieved_chunks_count": 0,
  "latency": {
    "retrieval_ms": 24.1,
    "rerank_ms": 118.4,
    "generation_ms": 0.0,
    "total_ms": 142.5
  }
}
```

---

## Testes e Qualidade de Código

Os testes não fazem chamadas reais ao Gemini nem baixam pesos do HuggingFace (dependências externas são mockadas):

```bash
# Executar suíte completa de testes
pytest

# Verificar lint e estilo com Ruff
ruff check src tests
```

---

## Decisões de Engenharia e Trade-offs

### 1. Tamanho do Chunk e Overlap (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`)
- **Chunks menores (300–400 chars):** aumentam a precisão do embedding em buscas pontuais, mas fragmentam cláusulas jurídicas longas (ex.: um *caput* separado de seus incisos ou exceções), prejudicando a compreensão do LLM e gerando citações incompletas.
- **Chunks maiores (1500–2000 chars):** preservam mais contexto ao redor da cláusula, mas diluem o vetor semântico (ruído no embedding), consomem mais tokens na geração e dificultam localizar o trecho exato.
- **Escolha (`800 / 150` com separadores hierárquicos):** equilibra granularidade semântica com preservação de parágrafos/sentenças inteiras; o overlap de ~19% evita que regras na fronteira entre dois blocos percam sentido.

### 2. Busca Híbrida (Vetorial + BM25 + RRF) vs. Vetorial Pura
- **Busca Vetorial Pura:** excelente para paráfrases e sinônimos (*"penalidade por atraso"* ↔ *"multa moratória"*), mas falha com frequência em identificadores exatos muito comuns em contratos e editais (ex.: `"Art. 155"`, `"Lei nº 14.133/2021"`, `"Item 9.4.2"`, siglas e códigos de anexo).
- **Busca Lexical (BM25) com normalização de acentos:** captura correspondências exatas de artigos, números e termos técnicos com latência de poucos milissegundos.
- **Reciprocal Rank Fusion (RRF, `k=60`):** elimina a necessidade de calibrar manualmente pesos entre escores de escalas incompatíveis (similaridade de cosseno `[0, 1]` vs. BM25 ilimitado), premiando fortemente trechos que aparecem bem posicionados nas duas listas.

### 3. Impacto do Cross-Encoder Reranker
- **Bi-Encoders (embeddings)** codificam pergunta e documento separadamente — rápidos para buscar em milhares de chunks, mas cegos à interação fina entre palavras da pergunta e condições do texto (*"exceto"*, *"não se aplica"*, *"até 30 dias"*).
- **Cross-Encoder (`mmarco-mMiniLMv2-L12-H384-v1`)** processa o par `(pergunta, chunk)` em atenção conjunta, elevando significativamente a precisão no Top-5 (especialmente em perguntas com negações ou valores numéricos próximos).
- **Trade-off de latência:** adiciona ~80–250 ms em CPU sobre os Top-15 candidatos do RRF, mas reduz o número de chunks enviados ao LLM (economizando tokens e reduzindo alucinação) e viabiliza o **limiar de corte pré-LLM (`RERANK_SCORE_THRESHOLD`)** para recusar consultas fora de escopo sem custo de geração.

### 4. Evolução para Produção (Próximos Passos)
- **Containerização:** empacotar API + Qdrant em servidor dedicado via `Docker` / `docker-compose`.
- **Avaliação Contínua (Evals):** construir um *golden dataset* de perguntas com respostas/páginas esperadas e medir `Recall@K`, `MRR`, *Faithfulness* e taxa de recusa correta (RAGAS / DeepEval) em CI.
- **OCR para PDFs Escaneados:** adicionar fallback de OCR (ex.: Tesseract ou Document AI) quando `loader.py` detectar páginas sem camada de texto.
