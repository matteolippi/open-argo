"""Load preference pairs from open datasets and normalize to :class:`Pair`.

Supported sources (all optional — ``datasets`` is only needed for the HF ones):

* ``ultrafeedback`` — HuggingFaceH4/ultrafeedback_binarized
* ``helpsteer2``    — nvidia/HelpSteer2 (pairwise variant)
* ``skywork``       — Skywork/Skywork-Reward-Preference-80K-v0.2
* ``jsonl``         — a local .jsonl file of Pair records (also our save format)
* ``synthetic``     — deterministic fake pairs for tests / no-network smoke runs

Every loader returns ``list[Pair]`` with ``p_rm`` unset; the offline precompute
step fills ``p_rm`` afterward.
"""

from __future__ import annotations

import json
from pathlib import Path

from open_argo.data.schema import Pair

# Registry of dataset-name -> HF (repo_id, config) for the "chosen/rejected" style
# pools. Kept tiny and explicit so it's obvious what's supported and easy to extend.
_HF_SOURCES = {
    "ultrafeedback": ("HuggingFaceH4/ultrafeedback_binarized", "train_prefs"),
    "skywork": ("Skywork/Skywork-Reward-Preference-80K-v0.2", "train"),
}

# LMArena human-preference battles: real head-to-head votes between many models
# on the same prompt. Unlike curated chosen/rejected sets, the two responses are
# of comparable, varied quality, so the RM's preference over them is non-trivial
# — the regime ARGO needs. Human labels enable the RM-vs-human ablation.
_ARENA_SOURCES = {
    "arena55k": "lmarena-ai/arena-human-preference-55k",
    "arena140k": "lmarena-ai/arena-human-preference-140k",
}


def load_pairs(source: str, *, limit: int | None = None, path: str | None = None) -> list[Pair]:
    """Load and normalize a preference-pair pool by source name.

    ``limit`` caps the number of pairs (useful for quick runs). ``path`` is
    required for the ``jsonl`` source.
    """
    if source == "synthetic":
        return _load_synthetic(limit or 256)
    if source == "jsonl":
        if path is None:
            raise ValueError("source='jsonl' requires path=<file.jsonl>")
        return load_jsonl(path, limit=limit)
    if source == "helpsteer2":
        return _load_helpsteer2(limit=limit)
    if source in _ARENA_SOURCES:
        return _load_arena(_ARENA_SOURCES[source], limit=limit)
    if source in _HF_SOURCES:
        return _load_hf_chosen_rejected(source, limit=limit)
    raise ValueError(f"unknown data source {source!r}; known: {_known_sources()}")


def _known_sources() -> list[str]:
    return ["synthetic", "jsonl", "helpsteer2", *_ARENA_SOURCES, *_HF_SOURCES]


# --------------------------------------------------------------------------- #
# JSONL (our own save/load format — also the precompute output)
# --------------------------------------------------------------------------- #
def load_jsonl(path: str | Path, *, limit: int | None = None) -> list[Pair]:
    pairs: list[Pair] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            pairs.append(Pair.model_validate_json(line))
            if limit is not None and len(pairs) >= limit:
                break
    return pairs


def save_jsonl(pairs: list[Pair], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(p.model_dump_json() + "\n")


# --------------------------------------------------------------------------- #
# Hugging Face loaders
# --------------------------------------------------------------------------- #
def _require_datasets():
    try:
        from datasets import load_dataset  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover - env-dependent
        raise ImportError(
            "This data source needs the `datasets` package. "
            "Install with: pip install 'open-argo[eval]'"
        ) from e
    return load_dataset


def _extract_text(turns) -> str:
    """Flatten a chat-format message list to a single string; pass through str."""
    if isinstance(turns, str):
        return turns
    if isinstance(turns, list):
        parts = []
        for m in turns:
            if isinstance(m, dict):
                parts.append(str(m.get("content", "")))
            else:
                parts.append(str(m))
        return "\n".join(parts).strip()
    return str(turns)


def _split_conversation(conv) -> tuple[str, str]:
    """Split a chat-format preference entry into (prompt, response).

    Datasets like Skywork-80K and ultrafeedback store ``chosen``/``rejected`` as
    full conversations ``[{role: user, ...}, {role: assistant, ...}]``. The
    response is the last assistant turn; the prompt is everything before it. If
    the entry is already a bare string, it is treated as the response with an
    empty prompt.
    """
    if not isinstance(conv, list) or not conv:
        return "", _extract_text(conv)
    last = conv[-1]
    response = str(last.get("content", "")) if isinstance(last, dict) else str(last)
    prompt = _extract_text(conv[:-1])
    return prompt, response


def _load_hf_chosen_rejected(source: str, *, limit: int | None) -> list[Pair]:
    load_dataset = _require_datasets()
    repo_id, split = _HF_SOURCES[source]
    ds = load_dataset(repo_id, split=split)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    pairs: list[Pair] = []
    for row in ds:
        prompt_c, chosen = _split_conversation(row["chosen"])
        prompt_r, rejected = _split_conversation(row["rejected"])
        prompt = row.get("prompt") or prompt_c or prompt_r
        # y1 = chosen so human_label is always 1 (chosen preferred over rejected).
        pairs.append(Pair(prompt=prompt, y1=chosen, y2=rejected, human_label=1))
    return pairs


def _load_arena(repo_id: str, *, limit: int | None) -> list[Pair]:
    """Load LMArena head-to-head battles as preference pairs.

    ``prompt``/``response_a``/``response_b`` are JSON-encoded multi-turn lists;
    we take the first exchange as a single-turn pair (y1=A, y2=B). The human label
    comes from the winner columns (ties / both-bad have no directional label and
    are kept with ``human_label=None`` so they still exercise the RM but are
    skipped by the human-label ablation).
    """
    load_dataset = _require_datasets()
    ds = load_dataset(repo_id, split="train")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    pairs: list[Pair] = []
    for row in ds:
        try:
            prompts = json.loads(row["prompt"])
            resp_a = json.loads(row["response_a"])
            resp_b = json.loads(row["response_b"])
        except (json.JSONDecodeError, TypeError):
            continue
        if not (prompts and resp_a and resp_b):
            continue
        prompt, y1, y2 = str(prompts[0]), str(resp_a[0]), str(resp_b[0])
        if not y1 or not y2 or y1 == "null" or y2 == "null":
            continue
        if row.get("winner_model_a"):
            human_label = 1
        elif row.get("winner_model_b"):
            human_label = 0
        else:
            human_label = None  # tie or both-bad
        pairs.append(Pair(prompt=prompt, y1=y1, y2=y2, human_label=human_label))
    return pairs


def _load_helpsteer2(*, limit: int | None) -> list[Pair]:
    load_dataset = _require_datasets()
    ds = load_dataset("nvidia/HelpSteer2", "preference", split="train")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    pairs: list[Pair] = []
    for row in ds:
        # preference_strength > 0 means response_2 preferred, < 0 means response_1.
        strength = row.get("preference_strength", 0)
        if strength == 0:
            continue  # skip ties
        y1, y2 = row["response_1"], row["response_2"]
        human_label = 1 if strength < 0 else 0
        pairs.append(Pair(prompt=row["prompt"], y1=y1, y2=y2, human_label=human_label))
    return pairs


# --------------------------------------------------------------------------- #
# Synthetic pool — deterministic, no network. Used by tests and smoke runs.
# --------------------------------------------------------------------------- #
def _load_synthetic(n: int) -> list[Pair]:
    """Build ``n`` toy pairs where y1 is 'better' by a legible, learnable signal.

    y1 responses are longer and end with a concrete example; y2 are terse. A
    mock RM/judge that rewards thoroughness will prefer y1, which lets the whole
    loop be exercised end-to-end offline.
    """
    topics = [
        "How do I reverse a linked list?",
        "Explain gradient descent.",
        "What causes rainbows?",
        "How does HTTPS work?",
        "Summarize the causes of WWI.",
        "What is a monad?",
        "How do vaccines work?",
        "Explain the CAP theorem.",
    ]
    pairs: list[Pair] = []
    for i in range(n):
        topic = topics[i % len(topics)]
        good = (
            f"{topic} Here is a thorough, step-by-step explanation with the key "
            f"idea stated first, then the reasoning, and finally a concrete "
            f"worked example so you can apply it yourself."
        )
        bad = f"{topic} It depends."
        pairs.append(Pair(prompt=topic, y1=good, y2=bad, human_label=1))
    return pairs
