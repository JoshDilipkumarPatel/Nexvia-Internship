"""Diversity reranking kernel using hybrid item similarity and Maximal Marginal Relevance (MMR)."""
from __future__ import annotations

from typing import Any
import numpy as np


def compute_item_similarity(
    item_a: str,
    item_b: str,
    embeddings: np.ndarray | None,
    item_to_idx: dict[str, int] | None,
    item_categories: dict[str, list[str]] | dict[str, set[str]] | None,
    alpha: float = 0.5,
) -> float:
    """Computes similarity in [0, 1] combining cosine similarity and genre Jaccard similarity.

    Fallbacks:
      - If embeddings missing: use genre similarity purely.
      - If genres missing: use embedding similarity purely.
      - If both missing: return 0.0.
    """
    id_a = str(item_a)
    id_b = str(item_b)

    has_emb = False
    sim_emb = 0.0
    if embeddings is not None and item_to_idx is not None and id_a in item_to_idx and id_b in item_to_idx:
        idx_a = item_to_idx[id_a]
        idx_b = item_to_idx[id_b]
        if 0 <= idx_a < len(embeddings) and 0 <= idx_b < len(embeddings):
            vec_a = embeddings[idx_a]
            vec_b = embeddings[idx_b]
            norm_a = float(np.linalg.norm(vec_a))
            norm_b = float(np.linalg.norm(vec_b))
            if norm_a > 1e-9 and norm_b > 1e-9:
                cos = float(np.dot(vec_a, vec_b)) / (norm_a * norm_b)
                sim_emb = max(0.0, min(1.0, cos))
                has_emb = True

    has_genre = False
    sim_genre = 0.0
    if item_categories is not None:
        genres_a = set(item_categories.get(id_a, []))
        genres_b = set(item_categories.get(id_b, []))
        if genres_a or genres_b:
            union = genres_a | genres_b
            intersection = genres_a & genres_b
            sim_genre = len(intersection) / len(union) if union else 0.0
            has_genre = True

    clamped_alpha = max(0.0, min(1.0, float(alpha)))
    if has_emb and has_genre:
        return float(clamped_alpha * sim_emb + (1.0 - clamped_alpha) * sim_genre)
    elif has_genre and not has_emb:
        return float(sim_genre)
    elif has_emb and not has_genre:
        return float(sim_emb)
    return 0.0


def maximal_marginal_relevance(
    candidates: list[dict[str, Any]],
    limit: int,
    diversity_lambda: float = 0.75,
    embeddings: np.ndarray | None = None,
    item_to_idx: dict[str, int] | None = None,
    item_categories: dict[str, list[str]] | dict[str, set[str]] | None = None,
    alpha: float = 0.5,
) -> list[dict[str, Any]]:
    """Reranks candidate items using Maximal Marginal Relevance (MMR).

    Greedily selects items trading off relevance vs redundancy:
        score_mmr = lambda * score_i - (1 - lambda) * max_{j in S} Sim(i, j)
    Top relevance item is chosen first.
    Original scores (item["score"]) are preserved in the returned candidate dicts.
    """
    if not candidates or limit <= 0:
        return []

    target_count = min(limit, len(candidates))
    scores = [float(c.get("score", 0.0)) for c in candidates]
    cand_ids = [str(c["item_id"]) for c in candidates]
    n = len(candidates)

    # 1. Pre-compute normalized candidate embedding vectors
    clamped_alpha = max(0.0, min(1.0, float(alpha)))
    has_embeddings = embeddings is not None and item_to_idx is not None
    emb_dim = embeddings.shape[1] if has_embeddings and len(embeddings.shape) > 1 else 0

    has_valid_emb = np.zeros(n, dtype=bool)
    normed_emb = np.zeros((n, emb_dim), dtype="float32") if emb_dim > 0 else None

    if has_embeddings and emb_dim > 0:
        for i, cid in enumerate(cand_ids):
            idx = item_to_idx.get(cid, -1)
            if 0 <= idx < len(embeddings):
                v = embeddings[idx]
                norm = float(np.linalg.norm(v))
                if norm > 1e-9:
                    normed_emb[i] = v / norm
                    has_valid_emb[i] = True

    # 2. Pre-compute candidate genre bitmasks
    has_valid_genre = np.zeros(n, dtype=bool)
    genre_masks = [0] * n
    if item_categories is not None:
        genre_vocab: dict[str, int] = {}
        for i, cid in enumerate(cand_ids):
            cats = item_categories.get(cid, [])
            if cats:
                mask = 0
                for cat in cats:
                    c_str = str(cat)
                    if c_str not in genre_vocab:
                        genre_vocab[c_str] = len(genre_vocab)
                    mask |= (1 << genre_vocab[c_str])
                genre_masks[i] = mask
                has_valid_genre[i] = (mask != 0)

    # Helper function to compute pre-indexed similarity between candidate i and candidate j
    def _sim(i: int, j: int) -> float:
        emb_ok = bool(has_valid_emb[i] and has_valid_emb[j])
        genre_ok = bool(has_valid_genre[i] or has_valid_genre[j])

        sim_e = 0.0
        if emb_ok and normed_emb is not None:
            sim_e = max(0.0, min(1.0, float(np.dot(normed_emb[i], normed_emb[j]))))

        sim_g = 0.0
        if genre_ok:
            mask_i = genre_masks[i]
            mask_j = genre_masks[j]
            union_mask = mask_i | mask_j
            if union_mask != 0:
                inter_mask = mask_i & mask_j
                sim_g = inter_mask.bit_count() / union_mask.bit_count()

        if emb_ok and genre_ok:
            return float(clamped_alpha * sim_e + (1.0 - clamped_alpha) * sim_g)
        elif genre_ok and not emb_ok:
            return float(sim_g)
        elif emb_ok and not genre_ok:
            return float(sim_e)
        return 0.0

    # First item: candidate with maximum relevance score
    first_idx = max(range(n), key=lambda i: (scores[i], -i))
    selected = [candidates[first_idx]]
    remaining_indices = [i for i in range(n) if i != first_idx]

    if target_count == 1:
        return selected

    max_sims = {i: _sim(i, first_idx) for i in remaining_indices}

    while len(selected) < target_count and remaining_indices:
        best_i = -1
        best_mmr_score = -float("inf")
        best_orig_score = -float("inf")

        for i in remaining_indices:
            sim = max_sims[i]
            mmr_score = diversity_lambda * scores[i] - (1.0 - diversity_lambda) * sim
            if (mmr_score > best_mmr_score) or (
                mmr_score == best_mmr_score and scores[i] > best_orig_score
            ):
                best_mmr_score = mmr_score
                best_orig_score = scores[i]
                best_i = i

        selected.append(candidates[best_i])
        newly_added_i = best_i
        remaining_indices.remove(best_i)

        for i in remaining_indices:
            new_sim = _sim(i, newly_added_i)
            if new_sim > max_sims[i]:
                max_sims[i] = new_sim

    return selected
