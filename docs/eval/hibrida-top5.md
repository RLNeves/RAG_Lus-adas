# Avaliação da pesquisa: híbrida, só as 5 encontradas (sem vizinhas)

Pesquisa híbrida do ticket #7 (vetores ChromaDB + BM25 com stemming português, fundidos por reciprocal rank fusion; 10 candidatas de cada pesquisa, 5 no fim), **sem** a expansão a vizinhas, para comparar com a referência só por vetores (`baseline-so-vetores.md`) com o mesmo número de estâncias. Gerado com:

```
uv run python -m lusiadas.evaluate --sem-vizinhas --label "..." --output <ficheiro>
```

## Resultado

Data: 2026-12-04 · pesquisa: híbrida (vetores + BM25 português, RRF), sem vizinhas · top_k=5 · embeddings: bge-m3 (Ollama)

- Taxa de acerto: **60%** (9/15 perguntas com resposta)
- Recall médio: **26%**

| id | categoria | acerto | recall | esperadas | encontradas | pesquisadas (por ordem) |
|---|---|---|---|---|---|---|
| ep-ines-de-castro | episodio | sim | 100% | 3-123, 3-130, 3-132 | 3-123, 3-130, 3-132 | 3-130, 3-123, 3-135, 3-132, 1-14 |
| ep-velho-do-restelo | episodio | **não** | 0% | 4-94, 4-95, 4-96 | — | 9-16, 5-1, 4-76, 8-13, 2-48 |
| ep-despedida-em-belem | episodio | **não** | 0% | 4-88, 4-89, 4-92, 4-93 | — | 7-73, 6-3, 5-75, 5-1, 1-1 |
| ep-adamastor | episodio | sim | 50% | 5-50, 5-51, 5-52, 5-59 | 5-50, 5-51 | 5-51, 5-60, 5-50, 3-143, 3-141 |
| ep-fernao-veloso | episodio | sim | 50% | 5-30, 5-31, 5-32, 5-35 | 5-30, 5-35 | 5-30, 7-15, 5-35, 9-69, 1-54 |
| ep-batalha-de-ourique | episodio | sim | 25% | 3-42, 3-45, 3-46, 3-53 | 3-42 | 3-42, 4-16, 3-73, 3-83, 3-118 |
| ep-batalha-de-aljubarrota | episodio | **não** | 0% | 4-30, 4-41, 4-42, 4-43 | — | 4-24, 8-34, 3-34, 8-22, 4-47 |
| ep-concilio-dos-deuses | episodio | sim | 25% | 1-20, 1-24, 1-30, 1-33 | 1-20 | 1-20, 1-42, 6-34, 6-7, 2-112 |
| ep-ilha-dos-amores | episodio | **não** | 0% | 9-18, 9-21, 9-22, 9-52 | — | 7-15, 9-49, 6-91, 1-52, 1-70 |
| ep-maquina-do-mundo | episodio | sim | 50% | 10-77, 10-78, 10-79, 10-80 | 10-79, 10-80 | 5-94, 10-80, 1-44, 10-79, 10-75 |
| pl-samorim | personagem_lugar | sim | 25% | 7-57, 7-59, 7-60, 7-62 | 7-59 | 7-75, 1-61, 9-8, 9-43, 7-59 |
| pl-rei-de-melinde | personagem_lugar | sim | 33% | 2-94, 2-95, 2-96 | 2-94 | 2-94, 2-97, 7-66, 2-70, 6-14 |
| pl-venus | personagem_lugar | **não** | 0% | 2-18, 2-19, 2-22 | — | 9-52, 2-56, 2-59, 5-34, 4-56 |
| pl-baco | personagem_lugar | **não** | 0% | 1-30, 1-31, 1-32 | — | 1-97, 9-39, 8-49, 1-29, 6-86 |
| pl-mocambique | personagem_lugar | sim | 33% | 1-53, 1-54, 1-55 | 1-54 | 1-54, 1-99, 1-103, 5-84, 4-9 |
| sr-terramoto-1755 | sem_resposta | — | — | — | — | 4-40, 8-5, 7-3, 6-60, 7-58 |
| sr-marques-de-pombal | sem_resposta | — | — | — | — | 3-98, 8-82, 2-2, 4-66, 2-3 |
| sr-alcacer-quibir | sem_resposta | — | — | — | — | 4-40, 3-67, 4-5, 4-55, 3-90 |
| sr-nascimento-camoes | sem_resposta | — | — | — | — | 2-10, 6-52, 10-44, 7-7, 3-70 |
| sr-bacalhau | sem_resposta | — | — | — | — | 10-12, 6-2, 10-133, 9-14, 4-64 |

## Observações

- Comparação com a referência só por vetores (5 estâncias): taxa de acerto 67% → 60%, recall médio 28% → 26%. A fusão com BM25, sozinha, não melhora este golden set.
- Ganhos: Fernão Veloso (5-35 entra), Inês de Castro e Moçambique mantêm-se. Perda: Baco (1-30 sai do top-5, trocado por 1-29); Adamastor perde 5-59.
- As falhas continuam a ser as perguntas por nome popular que não está nos versos (Velho do Restelo, Belém, Aljubarrota) ou por paráfrase (Ilha dos Amores, Vénus).
