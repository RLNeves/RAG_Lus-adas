# Avaliação da pesquisa: híbrida + vizinhas (configuração do ticket #7)

Pesquisa híbrida (vetores ChromaDB + BM25 com stemming português, fundidos por reciprocal rank fusion) com as 5 estâncias encontradas mais a anterior e a seguinte de cada uma, no mesmo canto, sem repetições, por ordem de canto e número. Gerado com:

```
uv run python -m lusiadas.evaluate --label "..." --output <ficheiro>
```

Atenção: com vizinhas cada pergunta devolve até 15 estâncias em vez de 5, por isso o recall não se compara diretamente com a referência só por vetores; a comparação justa (5 contra 5) está em `hibrida-top5.md`.

## Resultado

Data: 2026-12-04 · pesquisa: híbrida (vetores + BM25 português, RRF) + vizinhas · top_k=5 + vizinhas · embeddings: bge-m3 (Ollama)

- Taxa de acerto: **67%** (10/15 perguntas com resposta)
- Recall médio: **46%**

| id | categoria | acerto | recall | esperadas | encontradas | pesquisadas (por ordem) |
|---|---|---|---|---|---|---|
| ep-ines-de-castro | episodio | sim | 100% | 3-123, 3-130, 3-132 | 3-123, 3-130, 3-132 | 1-13, 1-14, 1-15, 3-122, 3-123, 3-124, 3-129, 3-130, 3-131, 3-132, 3-133, 3-134, 3-135, 3-136 |
| ep-velho-do-restelo | episodio | **não** | 0% | 4-94, 4-95, 4-96 | — | 2-47, 2-48, 2-49, 4-75, 4-76, 4-77, 5-1, 5-2, 8-12, 8-13, 8-14, 9-15, 9-16, 9-17 |
| ep-despedida-em-belem | episodio | **não** | 0% | 4-88, 4-89, 4-92, 4-93 | — | 1-1, 1-2, 5-1, 5-2, 5-74, 5-75, 5-76, 6-2, 6-3, 6-4, 7-72, 7-73, 7-74 |
| ep-adamastor | episodio | sim | 100% | 5-50, 5-51, 5-52, 5-59 | 5-50, 5-51, 5-52, 5-59 | 3-140, 3-141, 3-142, 3-143, 5-49, 5-50, 5-51, 5-52, 5-59, 5-60, 5-61 |
| ep-fernao-veloso | episodio | sim | 75% | 5-30, 5-31, 5-32, 5-35 | 5-30, 5-31, 5-35 | 1-53, 1-54, 1-55, 5-29, 5-30, 5-31, 5-34, 5-35, 5-36, 7-14, 7-15, 7-16, 9-68, 9-69, 9-70 |
| ep-batalha-de-ourique | episodio | sim | 25% | 3-42, 3-45, 3-46, 3-53 | 3-42 | 3-41, 3-42, 3-43, 3-72, 3-73, 3-74, 3-82, 3-83, 3-84, 3-117, 3-118, 3-119, 4-15, 4-16, 4-17 |
| ep-batalha-de-aljubarrota | episodio | **não** | 0% | 4-30, 4-41, 4-42, 4-43 | — | 3-33, 3-34, 3-35, 4-23, 4-24, 4-25, 4-46, 4-47, 4-48, 8-21, 8-22, 8-23, 8-33, 8-34, 8-35 |
| ep-concilio-dos-deuses | episodio | sim | 25% | 1-20, 1-24, 1-30, 1-33 | 1-20 | 1-19, 1-20, 1-21, 1-41, 1-42, 1-43, 2-111, 2-112, 2-113, 6-6, 6-7, 6-8, 6-33, 6-34, 6-35 |
| ep-ilha-dos-amores | episodio | **não** | 0% | 9-18, 9-21, 9-22, 9-52 | — | 1-51, 1-52, 1-53, 1-69, 1-70, 1-71, 6-90, 6-91, 6-92, 7-14, 7-15, 7-16, 9-48, 9-49, 9-50 |
| ep-maquina-do-mundo | episodio | sim | 75% | 10-77, 10-78, 10-79, 10-80 | 10-78, 10-79, 10-80 | 1-43, 1-44, 1-45, 5-93, 5-94, 5-95, 10-74, 10-75, 10-76, 10-78, 10-79, 10-80, 10-81 |
| pl-samorim | personagem_lugar | sim | 50% | 7-57, 7-59, 7-60, 7-62 | 7-59, 7-60 | 1-60, 1-61, 1-62, 7-58, 7-59, 7-60, 7-74, 7-75, 7-76, 9-7, 9-8, 9-9, 9-42, 9-43, 9-44 |
| pl-rei-de-melinde | personagem_lugar | sim | 100% | 2-94, 2-95, 2-96 | 2-94, 2-95, 2-96 | 2-69, 2-70, 2-71, 2-93, 2-94, 2-95, 2-96, 2-97, 2-98, 6-13, 6-14, 6-15, 7-65, 7-66, 7-67 |
| pl-venus | personagem_lugar | **não** | 0% | 2-18, 2-19, 2-22 | — | 2-55, 2-56, 2-57, 2-58, 2-59, 2-60, 4-55, 4-56, 4-57, 5-33, 5-34, 5-35, 9-51, 9-52, 9-53 |
| pl-baco | personagem_lugar | sim | 33% | 1-30, 1-31, 1-32 | 1-30 | 1-28, 1-29, 1-30, 1-96, 1-97, 1-98, 6-85, 6-86, 6-87, 8-48, 8-49, 8-50, 9-38, 9-39, 9-40 |
| pl-mocambique | personagem_lugar | sim | 100% | 1-53, 1-54, 1-55 | 1-53, 1-54, 1-55 | 1-53, 1-54, 1-55, 1-98, 1-99, 1-100, 1-102, 1-103, 1-104, 4-8, 4-9, 4-10, 5-83, 5-84, 5-85 |
| sr-terramoto-1755 | sem_resposta | — | — | — | — | 4-39, 4-40, 4-41, 6-59, 6-60, 6-61, 7-2, 7-3, 7-4, 7-57, 7-58, 7-59, 8-4, 8-5, 8-6 |
| sr-marques-de-pombal | sem_resposta | — | — | — | — | 2-1, 2-2, 2-3, 2-4, 3-97, 3-98, 3-99, 4-65, 4-66, 4-67, 8-81, 8-82, 8-83 |
| sr-alcacer-quibir | sem_resposta | — | — | — | — | 3-66, 3-67, 3-68, 3-89, 3-90, 3-91, 4-4, 4-5, 4-6, 4-39, 4-40, 4-41, 4-54, 4-55, 4-56 |
| sr-nascimento-camoes | sem_resposta | — | — | — | — | 2-9, 2-10, 2-11, 3-69, 3-70, 3-71, 6-51, 6-52, 6-53, 7-6, 7-7, 7-8, 10-43, 10-44, 10-45 |
| sr-bacalhau | sem_resposta | — | — | — | — | 4-63, 4-64, 4-65, 6-1, 6-2, 6-3, 9-13, 9-14, 9-15, 10-11, 10-12, 10-13, 10-132, 10-133, 10-134 |

## Observações

| pesquisa | estâncias | taxa de acerto | recall médio |
|---|---|---|---|
| só vetores (referência) | 5 | 67% | 28% |
| híbrida, sem vizinhas | 5 | 60% | 26% |
| híbrida + vizinhas | até 15 | 67% | 46% |

- As vizinhas sobem bastante o recall nos episódios que continuam de estância para estância (Adamastor 100%, Rei de Melinde 100%, Moçambique 100%, Fernão Veloso 75%, Máquina do Mundo 75%).
- Continuam a falhar: Velho do Restelo, Despedida em Belém, Aljubarrota, Ilha dos Amores e Vénus — nomes populares que não estão nos versos ou paráfrases. Candidatas a reranking ou a reformular a pergunta.
