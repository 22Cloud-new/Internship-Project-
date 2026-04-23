from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.lower())


def load_knowledge_documents(file_path: Path) -> List[str]:
    data = json.loads(file_path.read_text(encoding="utf-8"))
    documents: List[str] = []

    for plan in data["pricing_features"]:
        features = ", ".join(plan["features"]) if plan["features"] else "core editing tools"
        documents.append(
            (
                f"{plan['plan']} plan costs ${plan['price_per_month_usd']}/month. "
                f"It includes {plan['videos_per_month']} and {plan['resolution']}. "
                f"Features: {features}."
            )
        )

    for policy in data["policies"]:
        documents.append(f"Policy: {policy}")

    return documents


def _score_document(query_tokens: set[str], document: str) -> int:
    doc_lower = document.lower()
    doc_tokens = set(_tokenize(doc_lower))

    score = len(query_tokens.intersection(doc_tokens))

    if "refund" in query_tokens and "refund" in doc_lower:
        score += 2
    if "support" in query_tokens and "support" in doc_lower:
        score += 2
    if ("price" in query_tokens or "pricing" in query_tokens) and "costs $" in doc_lower:
        score += 2
    if "pro" in query_tokens and "pro plan" in doc_lower:
        score += 2
    if "basic" in query_tokens and "basic plan" in doc_lower:
        score += 2
    return score


def retrieve_relevant_chunks(query: str, documents: List[str], top_k: int = 2) -> List[str]:
    query_tokens = set(_tokenize(query))
    if not query_tokens:
        return documents[:top_k]

    scored = [(document, _score_document(query_tokens, document)) for document in documents]
    scored.sort(key=lambda item: item[1], reverse=True)

    top_scored = [document for document, score in scored if score > 0][:top_k]
    if top_scored:
        return top_scored
    return documents[:top_k]
