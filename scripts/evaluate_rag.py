"""Ragas evaluation of the RAG chain against the frozen golden set.

Loads the FROZEN corpus from ``eval/fixtures`` (never ``/data/``), generates an
answer + retrieved contexts for each golden question with the PRODUCTION chain
(LangChain + mistral-large), then scores four metrics with the MODERN Ragas
"collections" architecture: faithfulness, answer relevancy, context precision
(with reference) and context recall.

Why the modern architecture: Ragas 0.4.x redesigned its LLM layer
(``ragas.metrics.collections`` + ``InstructorLLM`` via ``instructor``). The
classic ``evaluate()`` + ``ragas.metrics`` path goes through a LangChain wrapper
whose multi-completion handling hangs with ChatMistralAI (answer_relevancy
strictness>1 -> timeout/NaN). The modern path generates the N questions as N
separate ``instructor`` calls, so strictness=3 works.

Note: ragas 0.4.3's ``llm_factory(provider="mistral")`` is itself broken (it
patches the client with the Anthropic-style ``client.messages.create``). We
bypass it by patching the Mistral client ourselves with ``instructor.from_mistral``
and constructing ``InstructorLLM`` directly.

Writes ``eval/reports/{date}.json`` and ``{date}.md``. Exits with a non-zero code
if a gated threshold is breached, so the GitHub Actions gate fails on a quality
regression.

    uv run python scripts/evaluate_rag.py --limit 2     # quick pipeline validation
    uv run python scripts/evaluate_rag.py               # full run (15 questions)

Requires MISTRAL_API_KEY in the environment (.env). Answers come from the
production model (mistral-large), the judge is mistral-small-2506 (best free-tier
limits), and answer_relevancy embeddings reuse mistral-embed via LiteLLM.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import instructor
import pandas as pd
from langchain_core.rate_limiters import InMemoryRateLimiter
from mistralai import Mistral

# Make ``src`` importable when running this file directly.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Compatibility shim (ragas 0.4.3 + langchain 1.x): ragas.llms.base hard-imports
# ``langchain_community.chat_models.vertexai.ChatVertexAI``, a path removed in
# langchain-community 0.4.x (Vertex AI moved to the standalone
# langchain-google-vertexai package). We never use Vertex (Mistral only), so we
# register a minimal stub module to satisfy the import. Must run before ragas.
import types  # noqa: E402

_VERTEXAI_MODULE = "langchain_community.chat_models.vertexai"
if _VERTEXAI_MODULE not in sys.modules:
    _vertex_stub = types.ModuleType(_VERTEXAI_MODULE)
    setattr(_vertex_stub, "ChatVertexAI", type("ChatVertexAI", (), {}))  # placeholder, never instantiated
    sys.modules[_VERTEXAI_MODULE] = _vertex_stub

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from ragas.embeddings import LiteLLMEmbeddings  # noqa: E402
    from ragas.llms.base import InstructorLLM  # noqa: E402
    from ragas.metrics.collections import (  # noqa: E402
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

from src.rag.chain import build_rag_chain, build_retriever, get_llm  # noqa: E402
from src.rag.embeddings import get_embeddings  # noqa: E402
from src.rag.index import load_index  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("evaluate_rag")

FIXTURES_INDEX = ROOT / "eval" / "fixtures" / "index" / "faiss"
GOLDEN_SET = ROOT / "eval" / "golden_set.json"
REPORTS_DIR = ROOT / "eval" / "reports"

JUDGE_EMBED_MODEL = "mistral/mistral-embed"  # litellm id for mistral-embed (answer_relevancy)

# Metric column names (and which are gated). The context metrics are reported
# for insight; only faithfulness + answer_relevancy gate the build.
METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
GATED = {"faithfulness", "answer_relevancy"}


def load_golden_set(path: Path) -> list[dict]:
    """Load the annotated questions, failing fast on an empty or unfinished set."""
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = data.get("questions", [])
    if not questions:
        raise ValueError(f"No questions found in {path}")
    unfinished = [q["id"] for q in questions if "À COMPLÉTER" in q.get("ground_truth", "")]
    if unfinished:
        logger.warning("Golden set has unfinished ground_truth: %s", unfinished)
    return questions


def _is_rate_limit(exc: Exception) -> bool:
    """True if the exception is a Mistral 429 rate-limit error."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429
    return "429" in str(exc) or "rate limit" in str(exc).lower()


def _invoke_with_backoff(fn, arg, *, max_attempts: int = 6, base_wait: float = 8.0) -> Any:
    """Call ``fn(arg)``, retrying on a Mistral 429 with exponential backoff."""
    for attempt in range(max_attempts):
        try:
            return fn(arg)
        except Exception as exc:  # noqa: BLE001
            if _is_rate_limit(exc) and attempt < max_attempts - 1:
                wait = base_wait * (2 ** attempt)
                logger.warning(
                    "Rate limit (429), retry in %.0fs [%d/%d]", wait, attempt + 1, max_attempts
                )
                time.sleep(wait)
            else:
                raise


def build_samples(questions: list[dict], chain, retriever, sleep: float = 0.0) -> list[dict]:
    """Generate an answer + retrieved contexts for each question.

    The retriever is queried separately (same config as the chain) to expose the
    retrieved contexts, which the chain itself does not return. On a deterministic,
    frozen corpus this matches exactly what the chain saw. Each Mistral call is
    wrapped in a 429-aware backoff.
    """
    samples: list[dict] = []
    for q in questions:
        question = q["question"]
        logger.info("[%s] %s", q["id"], question)
        answer = _invoke_with_backoff(chain.invoke, {"question": question})
        docs = _invoke_with_backoff(retriever.invoke, question)
        samples.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": question,
                "user_input": question,
                "response": answer,
                "retrieved_contexts": [d.page_content for d in docs],
                "reference": q["ground_truth"],
            }
        )
        if sleep:
            time.sleep(sleep)
    return samples


async def _ascore(metric, kwargs: dict, *, max_attempts: int = 6, base_wait: float = 8.0) -> float:
    """Run ``metric.ascore(**kwargs)``, retrying on 429; NaN on any other failure.

    A single metric failing on a single sample must not abort the whole run, so
    non-rate-limit errors are logged and yield NaN (mirrors the classic
    ``evaluate(raise_exceptions=False)`` behaviour).
    """
    for attempt in range(max_attempts):
        try:
            result = await metric.ascore(**kwargs)
            return float(result.value)
        except Exception as exc:  # noqa: BLE001
            if _is_rate_limit(exc) and attempt < max_attempts - 1:
                wait = base_wait * (2 ** attempt)
                logger.warning(
                    "Rate limit (429) on %s, retry in %.0fs [%d/%d]",
                    metric.name, wait, attempt + 1, max_attempts,
                )
                await asyncio.sleep(wait)
            else:
                logger.warning("Metric %s failed (%s) -> NaN", metric.name, type(exc).__name__)
                return float("nan")
    return float("nan")


async def score_samples(samples: list[dict], metrics_spec: list[tuple]) -> list[dict]:
    """Score every sample on every metric, sequentially (free-tier friendly).

    Sequential awaits keep at most one Mistral request in flight, which stays
    well under the judge model's rate limit without needing a rate limiter on the
    instructor client.
    """
    scores: list[dict] = []
    for i, sample in enumerate(samples, start=1):
        row = {}
        for metric, keys in metrics_spec:
            row[metric.name] = await _ascore(metric, {k: sample[k] for k in keys})
        scores.append(row)
        logger.info("scored %d/%d", i, len(samples))
    return scores


def write_reports(
    df: pd.DataFrame,
    means: dict[str, float],
    gated_means: dict[str, float],
    thresholds: dict[str, float],
    passed: bool,
    out_dir: Path,
) -> Path:
    """Write the JSON + Markdown reports for the day, return the markdown path.

    ``means`` are the overall averages (reported for all 4 metrics). The gate,
    however, is decided on ``gated_means`` — the gated metrics restricted to
    in-corpus questions, because answer relevancy is mechanically low on
    out-of-corpus fallback answers and would unfairly sink the global average.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()

    by_category = (
        df.groupby("category")[METRIC_NAMES].mean().round(3).to_dict(orient="index")
    )

    json_path = out_dir / f"{today}.json"
    json_path.write_text(
        json.dumps(
            {
                "date": today,
                "overall": {k: round(v, 3) for k, v in means.items()},
                "by_category": by_category,
                "gate_basis": "in_corpus",
                "gated_means": {k: round(v, 3) for k, v in gated_means.items()},
                "thresholds": thresholds,
                "passed": passed,
                "per_question": df.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
            default=float,
        ),
        encoding="utf-8",
    )

    lines = [
        f"# Rapport Ragas — {today}",
        "",
        f"**Statut du gate** : {'✅ PASS' if passed else '❌ FAIL'} "
        f"(calculé sur les questions in-corpus uniquement)",
        f"**Questions évaluées** : {len(df)}",
        "",
        "## Gate (in-corpus)",
        "",
        "| Métrique gated | Score in-corpus | Seuil |",
        "|---|---|---|",
    ]
    for name, thr in thresholds.items():
        lines.append(f"| {name} | {gated_means[name]:.3f} | {thr:.2f} |")
    lines += [
        "",
        "## Scores moyens (toutes questions)",
        "",
        "| Métrique | Score | Gated |",
        "|---|---|---|",
    ]
    for name in METRIC_NAMES:
        gated = "✅" if name in GATED else "—"
        lines.append(f"| {name} | {means[name]:.3f} | {gated} |")
    lines += ["", "## Par catégorie", "", "| Catégorie | " + " | ".join(METRIC_NAMES) + " |",
              "|---|" + "|".join(["---"] * len(METRIC_NAMES)) + "|"]
    for cat, scores in by_category.items():
        lines.append(f"| {cat} | " + " | ".join(f"{scores[c]:.3f}" for c in METRIC_NAMES) + " |")
    md_path = out_dir / f"{today}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def build_judge(model: str):
    """Build the modern Ragas judge LLM (instructor-patched Mistral client).

    Bypasses ragas 0.4.3's broken ``llm_factory(provider="mistral")`` by patching
    the Mistral client directly with ``instructor.from_mistral`` (async).
    """
    api_key = os.environ.get("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError("MISTRAL_API_KEY is missing (set it in .env).")
    patched = instructor.from_mistral(Mistral(api_key=api_key), use_async=True)
    return InstructorLLM(client=patched, model=model, provider="mistral")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ragas evaluation of the RAG chain (modern stack).")
    parser.add_argument("--golden", type=Path, default=GOLDEN_SET)
    parser.add_argument("--index", type=Path, default=FIXTURES_INDEX)
    parser.add_argument("--output", type=Path, default=REPORTS_DIR)
    parser.add_argument("--min-faithfulness", type=float, default=0.7)
    parser.add_argument("--min-answer-relevancy", type=float, default=0.7)
    parser.add_argument(
        "--judge-model",
        default="mistral-small-2506",
        help="Ragas judge model. mistral-small-2506 has the best free-tier limits (RPS 5, TPM 2.25M).",
    )
    parser.add_argument(
        "--strictness",
        type=int,
        default=3,
        help="answer_relevancy: number of questions generated per answer (3-5 ideal).",
    )
    parser.add_argument(
        "--chain-rps",
        type=float,
        default=0.3,
        help="Answer-generation requests/second (mistral-large has a tight 50k TPM cap → keep low).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N golden questions (quick validation run).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Extra pause (s) between questions during answer generation.",
    )
    parser.add_argument("--no-reranker", action="store_true", help="Disable cross-encoder (faster, lower fidelity)")
    args = parser.parse_args()

    use_reranker = not args.no_reranker
    questions = load_golden_set(args.golden)
    if args.limit:
        questions = questions[: args.limit]
    logger.info("Loaded %d golden questions", len(questions))

    # --- Phase 1: generate answers with the PRODUCTION chain (LangChain, mistral-large)
    # A rate limiter spaces the (few) generation calls under mistral-large's tight cap.
    chain_limiter = InMemoryRateLimiter(
        requests_per_second=args.chain_rps, check_every_n_seconds=0.1, max_bucket_size=1
    )
    embeddings = get_embeddings()
    vectorstore = load_index(args.index, embeddings)
    chain_llm = get_llm(rate_limiter=chain_limiter)  # production model (mistral-large-latest)
    chain = build_rag_chain(vectorstore, chain_llm, future_only=True, use_reranker=use_reranker)
    retriever = build_retriever(vectorstore, future_only=True, use_reranker=use_reranker)
    samples = build_samples(questions, chain, retriever, sleep=args.sleep)

    # --- Phase 2: score with the MODERN Ragas stack (instructor judge + collections)
    judge = build_judge(args.judge_model)
    judge_emb = LiteLLMEmbeddings(model=JUDGE_EMBED_MODEL, api_key=os.environ["MISTRAL_API_KEY"])
    metrics_spec = [
        (Faithfulness(llm=judge, name="faithfulness"),
         ["user_input", "response", "retrieved_contexts"]),
        (AnswerRelevancy(llm=judge, embeddings=judge_emb, strictness=args.strictness, name="answer_relevancy"),
         ["user_input", "response"]),
        (ContextPrecisionWithReference(llm=judge, name="context_precision"),
         ["user_input", "reference", "retrieved_contexts"]),
        (ContextRecall(llm=judge, name="context_recall"),
         ["user_input", "retrieved_contexts", "reference"]),
    ]

    logger.info(
        "Scoring: chain=%s, judge=%s, strictness=%d", chain_llm.model, args.judge_model, args.strictness
    )
    score_rows = asyncio.run(score_samples(samples, metrics_spec))

    meta = pd.DataFrame([{k: s[k] for k in ("id", "category", "question")} for s in samples])
    df = pd.concat([meta, pd.DataFrame(score_rows)], axis=1)

    means = {name: float(df[name].mean()) for name in METRIC_NAMES}
    thresholds = {
        "faithfulness": args.min_faithfulness,
        "answer_relevancy": args.min_answer_relevancy,
    }
    # The gate is decided on in-corpus questions only: out-of-corpus fallback
    # answers mechanically depress answer relevancy and would fail the gate for
    # the wrong reason. Falls back to all questions if no in-corpus category.
    in_corpus = df[df["category"] == "in_corpus"]
    gate_df = in_corpus if not in_corpus.empty else df
    gated_means = {name: float(gate_df[name].mean()) for name in thresholds}
    breaches = {
        name: (gated_means[name], thr)
        for name, thr in thresholds.items()
        if not (gated_means[name] >= thr)  # also catches NaN
    }
    passed = not breaches

    md_path = write_reports(df, means, gated_means, thresholds, passed, args.output)
    logger.info("Report written to %s", md_path)
    for name in METRIC_NAMES:
        logger.info("  %s: %.3f", name, means[name])

    if not passed:
        for name, (score, thr) in breaches.items():
            logger.error("GATE FAIL: %s = %.3f < %.2f", name, score, thr)
        sys.exit(1)
    logger.info("GATE PASS: all gated metrics >= threshold")


if __name__ == "__main__":
    main()
