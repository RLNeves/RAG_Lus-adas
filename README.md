# Conversa sobre *Os Lusíadas*

Uma aplicação local, aberta no browser, onde se fazem perguntas sobre *Os Lusíadas*, de Luís de Camões. Cada resposta é escrita em português de Portugal moderno, usa apenas o texto do poema e indica sempre o canto e a estância de onde vem a informação. Por baixo da resposta aparecem os versos originais das estâncias usadas. Se o poema não tiver a resposta, a aplicação diz que não a encontra em vez de inventar.

Quem escreve as respostas é escolhido na página: o Claude (pela API da Anthropic, com a sua própria chave) ou um modelo local pelo Ollama (grátis, sem chave).

![A página a responder a "Quem é o Adamastor?" com o modelo local](docs/img/adamastor-ollama.png)

*A pergunta "Quem é o Adamastor?" respondida pelo modelo local (`qwen3:8b`), com as estâncias usadas abertas por baixo. Esta resposta real mostra também as limitações do modelo local descritas mais abaixo: formas do português do Brasil ("em uma", "sua história") e pormenores que não estão nos versos.*

![Uma pergunta de seguimento na mesma conversa: "Quem é Inês de Castro?" e depois "E porque é que a mataram?"](docs/img/ines-seguimento-ollama.png)

*Uma pergunta de seguimento, também com o modelo local. "E porque é que a mataram?" não diz de quem se fala; a pergunta é reescrita a partir da conversa antes de pesquisar, e a resposta cita a estância certa (Canto III, estância 123: "Tirar Inês ao mundo determina"). As limitações do modelo local voltam a aparecer: formas do Brasil ("seu filho", "em um caso") e pormenores inventados, como a "descoberta do Brasil" na primeira resposta.*

## Como funciona

É um sistema RAG (*Retrieval-Augmented Generation*): primeiro procura no poema as estâncias que interessam à pergunta, depois entrega-as a um modelo de linguagem, que escreve a resposta só com base nelas.

1. O poema é dividido nas suas 1102 estâncias, cada uma com o canto e o número.
2. Cada estância é convertida num vetor (*embedding*) com o modelo `bge-m3`, pelo Ollama, e guardada numa base ChromaDB local.
3. Para cada pergunta, a pesquisa é híbrida: combina a pesquisa por vetores (ChromaDB) com a pesquisa por palavras (BM25 com *stemming* em português). Ficam as 5 estâncias mais relevantes, e a cada uma junta-se a anterior e a seguinte do mesmo canto, para os episódios que continuam de estância para estância não perderem o contexto.
4. O Claude ou o modelo local do Ollama recebe essas estâncias e escreve a resposta, citando canto e estância.
5. Nas perguntas de seguimento ("e depois, o que acontece?"), a pergunta é primeiro reescrita a partir da conversa, para a pesquisa perceber de que se está a falar.

```mermaid
flowchart LR
    A[1102 estâncias] --> B[embeddings bge-m3]
    B --> C[(ChromaDB)]
    A --> D[(BM25 português)]
    Q[pergunta] --> E[pesquisa híbrida<br/>top 5 + vizinhas]
    C --> E
    D --> E
    E --> F[Claude ou Qwen]
    F --> G[resposta com citações<br/>e versos originais]
```

O projeto usa o [LlamaIndex](https://www.llamaindex.ai/) para a indexação, a pesquisa e a conversa, e o [Streamlit](https://streamlit.io/) para a página.

## Requisitos

- **Python 3.14**
- **[uv](https://docs.astral.sh/uv/)**, que instala o Python certo e as dependências
- **[Ollama](https://ollama.com/)**, com dois modelos:
  - `bge-m3` (cerca de 1,2 GB), para os *embeddings*; é sempre necessário, mesmo para usar o Claude
  - `qwen3:8b` (cerca de 5,2 GB), para as respostas com o modelo local
- **Opcional:** uma chave da API da Anthropic, para as respostas com o Claude

## Instalação

**1. Clonar o repositório e instalar as dependências**

```bash
git clone https://github.com/RLNeves/RAG_Lus-adas.git
cd RAG_Lus-adas
uv sync
```

**2. Descarregar os modelos do Ollama** (com a aplicação Ollama aberta, ou `ollama serve` a correr)

```bash
ollama pull bge-m3
ollama pull qwen3:8b
```

**3. Criar o ficheiro de configuração**

Copie `.env.example` para `.env`:

```bash
cp .env.example .env          # Linux, macOS ou Git Bash
copy .env.example .env        # Windows (cmd ou PowerShell)
```

Variáveis disponíveis no `.env`:

| variável | para que serve | valor por omissão |
|---|---|---|
| `LLM_PROVIDER` | quem responde quando a página abre: `claude` ou `ollama` | `claude` |
| `ANTHROPIC_API_KEY` | chave da API da Anthropic (só para o Claude) | vazia |
| `CLAUDE_MODEL` | modelo Claude usado nas respostas | `claude-sonnet-5-5` |
| `OLLAMA_BASE_URL` | endereço do servidor Ollama | `http://localhost:11434` |
| `OLLAMA_MODEL` | modelo local usado nas respostas | `qwen3:8b` |
| `EMBEDDING_MODEL` | modelo de *embeddings* do Ollama | `bge-m3` |

Sem chave da Anthropic, ponha `LLM_PROVIDER=ollama` para a página abrir já com o modelo local.

**Sobre a chave da Anthropic:**

- A chave só é lida do ficheiro `.env` (ou do ambiente). A página nunca pede para a colar.
- **Nunca faça commit do `.env`.** O ficheiro já está no `.gitignore`; não o retire de lá nem o copie para outro sítio do repositório.
- Defina um **limite de gasto baixo** na [Claude Console](https://console.anthropic.com/), para um engano não sair caro.
- Custo aproximado com o Claude Sonnet 5.5: cerca de **1,5 cêntimos por pergunta**.
- O Ollama é grátis, mas num computador sem placa gráfica é lento: conte com **30 a 90 segundos por resposta**.

**4. Indexar o poema**

```bash
uv run python -m lusiadas.index
```

Gera os *embeddings* das 1102 estâncias e guarda-os na pasta `.chroma/` (fora do git). Demora alguns minutos num computador sem placa gráfica. Só é preciso correr uma vez; se o voltar a correr, a base é construída de raiz. Volte a corrê-lo depois de atualizar o projeto se a página disser que o poema ainda não foi indexado (um índice de uma versão anterior não é reaproveitado). Se a aplicação estiver aberta, reinicie-a depois de indexar.

**5. Abrir a aplicação**

```bash
uv run streamlit run app.py
```

O Streamlit abre a página no browser (por omissão em http://localhost:8501). Na barra lateral escolhe-se quem escreve as respostas e há um botão "Nova conversa". A conversa vive só na sessão do browser; nada fica guardado no disco.

## Comandos

| para quê | comando |
|---|---|
| indexar o poema | `uv run python -m lusiadas.index` |
| abrir a aplicação | `uv run streamlit run app.py` |
| correr os testes | `uv run pytest` |
| avaliar a pesquisa (híbrida + vizinhas) | `uv run python -m lusiadas.evaluate` |
| avaliar só as 5 estâncias encontradas | `uv run python -m lusiadas.evaluate --sem-vizinhas` |

Os testes não precisam do Ollama nem da base indexada. A avaliação precisa dos dois. Também aceita `--label "descrição"` (vai para o cabeçalho do relatório) e `--output <ficheiro>` (guarda o relatório em Markdown), por exemplo:

```bash
uv run python -m lusiadas.evaluate --label "híbrida + vizinhas" --output docs/eval/hibrida-vizinhas.md
```

## Avaliação da pesquisa

Para medir a pesquisa com números há um *golden set* em [`data/golden-set.json`](data/golden-set.json): 20 perguntas, cada uma com as estâncias que contêm a resposta, confirmadas lendo os versos.

- 10 sobre episódios conhecidos (Inês de Castro, Adamastor, Velho do Restelo, ...)
- 5 sobre personagens ou lugares (Samorim, Rei de Melinde, Vénus, ...)
- 5 sem resposta no poema (terramoto de 1755, Marquês de Pombal, ...), registadas mas fora das métricas nesta versão

São medidas duas coisas nas 15 perguntas com resposta:

- **Taxa de acerto:** percentagem de perguntas em que pelo menos uma estância esperada aparece nos resultados.
- **Recall médio:** percentagem das estâncias esperadas que aparecem nos resultados, em média.

| pesquisa | estâncias devolvidas | taxa de acerto | recall médio | relatório |
|---|---|---|---|---|
| só vetores (referência) | 5 | 67% | 28% | [baseline-so-vetores.md](docs/eval/baseline-so-vetores.md) |
| híbrida (vetores + BM25), sem vizinhas | 5 | 60% | 26% | [hibrida-top5.md](docs/eval/hibrida-top5.md) |
| híbrida + vizinhas (configuração atual) | até 15 | 67% | 46% | [hibrida-vizinhas.md](docs/eval/hibrida-vizinhas.md) |

O que estes números mostram:

- **O BM25 não melhorou as 5 primeiras estâncias neste golden set.** Com o mesmo número de estâncias, a pesquisa híbrida ficou ligeiramente abaixo da pesquisa só por vetores. O BM25 entrou para apanhar nomes próprios raros (Taprobana, Samorim, Melinde), mas esse ganho não aparece nestas 20 perguntas.
- **As vizinhas subiram bastante o recall** (de 26% para 46%), sobretudo nos episódios que continuam de estância para estância (Adamastor, Rei de Melinde e Moçambique a 100%). A comparação não é de igual para igual, porque devolvem até 15 estâncias em vez de 5.
- **As falhas que restam são nomes populares de episódios que os versos não usam:** Velho do Restelo, Despedida em Belém, Aljubarrota, Ilha dos Amores e Vénus (que no poema aparece também como "Ericina"). São candidatas a *reranking* ou a reformular a pergunta antes de pesquisar.

## Limitações conhecidas

- **O modelo local (Qwen) nem sempre cumpre as regras.** Às vezes mistura formas do português do Brasil e pode citar estâncias que não estão entre as pesquisadas. Confirme sempre as citações nos versos mostrados por baixo da resposta.
- **Falhas da edição do Project Gutenberg**, tratadas no código e cobertas por testes:
  - O Canto III imprime o número "22" duas vezes; a primeira é a estância 21. Por isso as estâncias são numeradas pela posição dentro do canto, não pelo número impresso.
  - Há três títulos do editor colados aos versos ("Informações. A Ilha de Moçambique.", "Morte de Inês de Castro" e "Fala do Samorim ao Gama"). São separados dos versos e guardados como título das estâncias I.54, III.130 e VIII.61.
  - A estância 15 do Canto VII tem só 7 versos nesta edição (falta "Onde vem semear de Cristo a lei,"). Fica como está impressa.
- **Windows e pastas com acentos.** No Windows, o ChromaDB não consegue guardar os vetores numa pasta cujo caminho tenha caracteres fora do ASCII (por exemplo `RAG_Lusíadas`), e falha sem avisar. O código contorna isto usando o nome curto 8.3 da pasta (por exemplo `RAG_LU~1`). Se os nomes curtos estiverem desativados no seu disco, a indexação e a página param com uma mensagem a explicar o problema; nesse caso, mova o projeto para uma pasta com um caminho só com caracteres ASCII (ou mude o nome da pasta).
- A pesquisa não tem *reranking*, e só a pesquisa é avaliada automaticamente; a qualidade das respostas e a recusa verificam-se à mão.

## Créditos e licença

- Texto do poema: *Os Lusíadas*, de Luís Vaz de Camões, [Project Gutenberg eBook #3333](https://www.gutenberg.org/ebooks/3333). Está no domínio público e é distribuído sem alterações em [`data/os-lusiadas.txt`](data/os-lusiadas.txt), com o cabeçalho e a licença do Project Gutenberg incluídos no ficheiro.
- Código: [licença MIT](LICENSE).
- Construído com [LlamaIndex](https://www.llamaindex.ai/), [ChromaDB](https://www.trychroma.com/), [Streamlit](https://streamlit.io/), [Ollama](https://ollama.com/) e a API da [Anthropic](https://www.anthropic.com/).
