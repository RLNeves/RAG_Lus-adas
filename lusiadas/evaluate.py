"""Measure retrieval quality with the golden set (needs Ollama and the indexed poem):

    uv run python -m lusiadas.evaluate
    uv run python -m lusiadas.evaluate --label "híbrida + vizinhas" --output docs/eval/<file>.md
    uv run python -m lusiadas.evaluate --sem-vizinhas   # only the 5 hits, without neighbours

For each question it runs the retrieval and checks which expected stanzas came back.
Hit rate: share of answerable questions with at least one expected stanza retrieved.
Mean recall: share of the expected stanzas retrieved, averaged over answerable questions.
Questions with no answer in the poem are listed but left out of both metrics.
"""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from lusiadas.cli import run_cli
from lusiadas.config import REPO_ROOT, Config
from lusiadas.retrieval import TOP_K, open_configured_retriever

GOLDEN_SET_PATH = REPO_ROOT / "data" / "golden-set.json"

# Question categories, as written in the golden set (Portuguese data).
EPISODE = "episodio"
CHARACTER_OR_PLACE = "personagem_lugar"
UNANSWERABLE = "sem_resposta"


@dataclass(frozen=True)
class GoldenQuestion:
    id: str
    category: str
    question: str
    expected: tuple[str, ...]
    """Ids of the stanzas that contain the answer ("canto-number"); empty if unanswerable."""
    note: str = ""

    @property
    def answerable(self) -> bool:
        return self.category != UNANSWERABLE


@dataclass(frozen=True)
class QuestionResult:
    question: GoldenQuestion
    retrieved: tuple[str, ...]

    @property
    def found(self) -> tuple[str, ...]:
        return tuple(sid for sid in self.question.expected if sid in self.retrieved)

    @property
    def hit(self) -> bool | None:
        return bool(self.found) if self.question.answerable else None

    @property
    def recall(self) -> float | None:
        if not self.question.answerable:
            return None
        return len(self.found) / len(self.question.expected)


@dataclass(frozen=True)
class Report:
    results: tuple[QuestionResult, ...]

    @property
    def _scored(self) -> list[QuestionResult]:
        return [r for r in self.results if r.question.answerable]

    @property
    def answerable(self) -> int:
        return len(self._scored)

    @property
    def hits(self) -> int:
        return sum(1 for r in self._scored if r.hit)

    @property
    def hit_rate(self) -> float | None:
        """None when there are no answerable questions."""
        return self.hits / self.answerable if self.answerable else None

    @property
    def mean_recall(self) -> float | None:
        """None when there are no answerable questions."""
        if not self.answerable:
            return None
        return sum(r.recall for r in self._scored) / self.answerable


def load_golden_set(path: Path = GOLDEN_SET_PATH) -> list[GoldenQuestion]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        GoldenQuestion(
            id=item["id"],
            category=item["category"],
            question=item["question"],
            expected=tuple(item["expected"]),
            note=item.get("note", ""),
        )
        for item in data["questions"]
    ]


def evaluate(golden: list[GoldenQuestion], retrieve: Callable[[str], list[str]]) -> Report:
    """Run retrieve (question text -> stanza ids, in the retriever's order) for every question."""
    return Report(tuple(QuestionResult(q, tuple(retrieve(q.question))) for q in golden))


def format_report(report: Report) -> str:
    """Markdown: summary followed by one row per question."""
    if report.answerable:
        summary = [
            f"- Taxa de acerto: **{report.hit_rate:.0%}** "
            f"({report.hits}/{report.answerable} perguntas com resposta)",
            f"- Recall médio: **{report.mean_recall:.0%}**",
        ]
    else:
        summary = ["- Taxa de acerto e recall médio: — (sem perguntas com resposta)"]
    lines = [
        *summary,
        "",
        "| id | categoria | acerto | recall | esperadas | encontradas | pesquisadas (por ordem) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in report.results:
        q = r.question
        hit = "—" if r.hit is None else ("sim" if r.hit else "**não**")
        recall = "—" if r.recall is None else f"{r.recall:.0%}"
        lines.append(
            f"| {q.id} | {q.category} | {hit} | {recall} | {', '.join(q.expected) or '—'} "
            f"| {', '.join(r.found) or '—'} | {', '.join(r.retrieved)} |"
        )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    # The flags and help are for the reader, so they are in Portuguese.
    parser = argparse.ArgumentParser(description="Avalia a pesquisa com o golden set.")
    parser.add_argument("--output", type=Path, help="guarda também o relatório neste ficheiro")
    parser.add_argument(
        "--label", default="configuração atual", help='descrição da pesquisa, ex. "só vetores"'
    )
    parser.add_argument(
        "--sem-vizinhas",
        dest="no_neighbours",
        action="store_true",
        help="avalia só as 5 estâncias encontradas, sem a anterior e a seguinte de cada uma",
    )
    return parser.parse_args()


def _run(args: argparse.Namespace, config: Config) -> None:
    golden = load_golden_set()
    retriever = open_configured_retriever(config, neighbours=not args.no_neighbours)
    print(f"A avaliar {len(golden)} perguntas ...", file=sys.stderr)
    report = evaluate(golden, lambda text: [s.id for s in retriever.retrieve(text)])

    header = (
        f"Data: {date.today().isoformat()} · pesquisa: {args.label} · "
        f"top_k={TOP_K}{'' if args.no_neighbours else ' + vizinhas'} · "
        f"embeddings: {config.embedding_model} (Ollama)"
    )
    text = f"{header}\n\n{format_report(report)}\n"
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"Relatório guardado em {args.output}", file=sys.stderr)


def main() -> None:
    run_cli(lambda config: _run(_parse_args(), config))


if __name__ == "__main__":
    main()
