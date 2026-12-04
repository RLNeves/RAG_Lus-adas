# Avaliação da pesquisa: referência só por vetores

Primeiro número de referência do golden set (`data/golden-set.json`), antes da pesquisa híbrida (ticket #7). Gerado com:

```
uv run python -m lusiadas.evaluate --label "só vetores (ChromaDB, cosseno)" --output <ficheiro>
```

Configuração: índice ChromaDB com uma entrada por estância, distância cosseno, embeddings `bge-m3` via Ollama, top_k=5, sem BM25 nem expansão a vizinhas. As perguntas sem resposta ficam listadas mas fora da métrica.

## Resultado

Data: 2026-12-04 · pesquisa: só vetores (ChromaDB, cosseno) · top_k=5 · embeddings: bge-m3 (Ollama)

- Taxa de acerto: **67%** (10/15 perguntas com resposta)
- Recall médio: **28%**

| id | categoria | acerto | recall | esperadas | encontradas | pesquisadas (por ordem) |
|---|---|---|---|---|---|---|
| ep-ines-de-castro | episodio | sim | 100% | 3-123, 3-130, 3-132 | 3-123, 3-130, 3-132 | 3-123, 3-132, 3-130, 3-135, 5-81 |
| ep-velho-do-restelo | episodio | **não** | 0% | 4-94, 4-95, 4-96 | — | 4-76, 5-1, 9-16, 2-48, 6-54 |
| ep-despedida-em-belem | episodio | **não** | 0% | 4-88, 4-89, 4-92, 4-93 | — | 5-1, 5-75, 1-56, 7-73, 6-3 |
| ep-adamastor | episodio | sim | 75% | 5-50, 5-51, 5-52, 5-59 | 5-50, 5-51, 5-59 | 5-51, 5-50, 5-60, 5-59, 10-80 |
| ep-fernao-veloso | episodio | sim | 25% | 5-30, 5-31, 5-32, 5-35 | 5-30 | 5-30, 9-69, 10-126, 7-30, 3-62 |
| ep-batalha-de-ourique | episodio | sim | 25% | 3-42, 3-45, 3-46, 3-53 | 3-42 | 3-118, 3-42, 3-73, 4-59, 4-16 |
| ep-batalha-de-aljubarrota | episodio | **não** | 0% | 4-30, 4-41, 4-42, 4-43 | — | 8-22, 4-24, 4-47, 1-13, 3-34 |
| ep-concilio-dos-deuses | episodio | sim | 25% | 1-20, 1-24, 1-30, 1-33 | 1-20 | 1-20, 6-34, 6-7, 1-42, 10-89 |
| ep-ilha-dos-amores | episodio | **não** | 0% | 9-18, 9-21, 9-22, 9-52 | — | 6-91, 1-70, 4-83, 7-31, 9-43 |
| ep-maquina-do-mundo | episodio | sim | 50% | 10-77, 10-78, 10-79, 10-80 | 10-79, 10-80 | 10-80, 5-94, 10-79, 5-59, 6-75 |
| pl-samorim | personagem_lugar | sim | 25% | 7-57, 7-59, 7-60, 7-62 | 7-59 | 7-75, 9-8, 7-59, 2-103, 10-79 |
| pl-rei-de-melinde | personagem_lugar | sim | 33% | 2-94, 2-95, 2-96 | 2-94 | 2-94, 2-97, 7-58, 7-66, 7-44 |
| pl-venus | personagem_lugar | **não** | 0% | 2-18, 2-19, 2-22 | — | 2-59, 5-34, 10-27, 9-52, 2-64 |
| pl-baco | personagem_lugar | sim | 33% | 1-30, 1-31, 1-32 | 1-30 | 1-97, 9-39, 8-49, 6-86, 1-30 |
| pl-mocambique | personagem_lugar | sim | 33% | 1-53, 1-54, 1-55 | 1-54 | 1-54, 5-84, 1-103, 1-99, 10-137 |
| sr-terramoto-1755 | sem_resposta | — | — | — | — | 7-3, 6-60, 8-24, 4-40, 8-5 |
| sr-marques-de-pombal | sem_resposta | — | — | — | — | 8-82, 4-66, 5-50, 1-77, 3-86 |
| sr-alcacer-quibir | sem_resposta | — | — | — | — | 3-67, 4-5, 3-90, 3-83, 3-23 |
| sr-nascimento-camoes | sem_resposta | — | — | — | — | 6-52, 10-44, 3-70, 2-10, 10-39 |
| sr-bacalhau | sem_resposta | — | — | — | — | 10-12, 6-2, 10-133, 9-14, 4-64 |

## Observações

- Falham as perguntas cujo nome popular não está nos versos (Velho do Restelo, Belém, Aljubarrota) e as que descrevem o episódio por paráfrase (Ilha dos Amores, Vénus em Mombaça, que no poema é "Ericina").
- O recall é baixo mesmo nos acertos: quase sempre só a estância que nomeia a personagem ou o lugar aparece nas 5; as estâncias seguintes do mesmo episódio ficam de fora (candidatas a expansão a vizinhas).
