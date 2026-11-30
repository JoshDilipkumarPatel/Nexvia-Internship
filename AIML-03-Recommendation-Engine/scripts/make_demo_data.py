"""Create a deterministic MovieLens-shaped demo data set; no licensed data included."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_demo_data(output_dir: Path = Path("data/raw"), seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_users = 100
    n_items = 300
    n_genres = 5
    items_per_genre = n_items // n_genres  # 60 items per genre
    steps_per_user = 40
    rows = n_users * steps_per_user  # 4000 rows

    genres = ["Action", "Comedy", "Drama", "Sci-Fi", "Thriller"]

    # Within each genre of 60 items:
    # - pos 0..29: sub-cluster 0 (pos 0..19 high-quality Zipf head, 20..29 lower-quality tail)
    # - pos 30..59: sub-cluster 1 (pos 30..49 high-quality Zipf head, 50..59 lower-quality tail)
    item_genres = np.array([(m - 1) // items_per_genre for m in range(1, n_items + 1)])
    pos_in_genre = np.array([(m - 1) % items_per_genre for m in range(1, n_items + 1)])
    item_sub = (pos_in_genre >= (items_per_genre // 2)).astype(int)
    rank_in_sub = pos_in_genre % (items_per_genre // 2)  # 0..29

    is_head = rank_in_sub < 20
    tail_denom = np.maximum(rank_in_sub - 19.0, 1.0)
    zipf_quality = np.where(
        is_head,
        1.0 / np.power(rank_in_sub + 1.0, 0.70),
        0.10 / np.power(tail_denom, 0.70),
    )

    # Interleave users through time so every evaluation user has genuine prior history.
    users = np.tile(np.arange(1, n_users + 1), steps_per_user)
    # 30-minute ticks (~83.3 days total) so 30-day recency half-life creates real temporal signal.
    timestamps = 1_700_000_000 + np.arange(rows, dtype=np.int64) * 1800

    all_items = np.arange(1, n_items + 1)
    user_seen: dict[int, set[int]] = {u: set() for u in range(1, n_users + 1)}

    movie_ids = np.empty(rows, dtype=np.int64)
    rating_vals = np.empty(rows, dtype=np.float64)

    for idx in range(rows):
        u = int(users[idx])
        step = idx // n_users  # 0..39

        u_genre = (u - 1) % n_genres
        u_sub = ((u - 1) // n_genres) % 2

        genre_match = item_genres == u_genre
        sub_match = genre_match & (item_sub == u_sub)
        other_sub = genre_match & (item_sub != u_sub)

        # In train (steps 0..27), users build clear genre/sub-cluster history (~64% sub_match, ~24% other_sub, ~12% explore)
        # while preserving ~12 unseen head items in sub_match for validation & test.
        # Note: wave_weights favour head items consistently with realistic temporal momentum.
        roll = rng.random()
        if roll < 0.64:
            cluster_weights = np.where(sub_match, 30.0, np.where(other_sub, 0.4, 0.01))
            wave_weights = np.where(is_head, 2.5 if step >= 12 else 1.4, 0.25)
        elif roll < 0.88:
            cluster_weights = np.where(other_sub, 12.0, np.where(sub_match, 0.6, 0.1))
            wave_weights = np.where(is_head, 1.2, 0.8)
        else:
            cluster_weights = np.where(genre_match, 0.2, 1.0)
            wave_weights = np.where(is_head, 1.2, 0.8)

        weights = cluster_weights * zipf_quality * wave_weights

        seen = user_seen[u]
        if seen:
            mask = np.isin(all_items, list(seen), invert=True)
            weights = np.where(mask, weights, 0.0)

        total_w = float(weights.sum())
        if total_w <= 0.0:
            unseen_mask = np.isin(all_items, list(seen), invert=True)
            probs = unseen_mask.astype(np.float64)
            probs /= probs.sum()
        else:
            probs = weights / total_w

        chosen = int(rng.choice(all_items, p=probs))
        user_seen[u].add(chosen)
        movie_ids[idx] = chosen

        # Causal rating model based strictly on user-item affinity and item quality tier
        m_idx = chosen - 1
        in_pref_sub = bool(item_genres[m_idx] == u_genre and item_sub[m_idx] == u_sub)
        in_pref_genre = bool(item_genres[m_idx] == u_genre)
        high_quality = bool(rank_in_sub[m_idx] < 16)
        mid_quality = bool(rank_in_sub[m_idx] < 20)

        if in_pref_sub and high_quality:
            p_pos = 0.96
        elif in_pref_sub and mid_quality:
            p_pos = 0.85
        elif in_pref_genre and high_quality:
            p_pos = 0.30
        else:
            p_pos = 0.08

        if rng.random() < p_pos:
            rating_vals[idx] = float(rng.choice([4.0, 5.0], p=[0.4, 0.6]))
        else:
            rating_vals[idx] = float(rng.choice([1.0, 2.0, 3.0], p=[0.2, 0.4, 0.4]))

    ratings = pd.DataFrame({
        "userId": users,
        "movieId": movie_ids,
        "rating": rating_vals,
        "timestamp": timestamps,
    })

    output_dir.mkdir(parents=True, exist_ok=True)
    ratings.to_csv(output_dir / "demo_ratings.csv", index=False)

    movies = pd.DataFrame({
        "movieId": np.arange(1, n_items + 1),
        "title": [f"Demo movie {movie_id}" for movie_id in range(1, n_items + 1)],
        "genres": [genres[(movie_id - 1) // items_per_genre] for movie_id in range(1, n_items + 1)],
    })
    movies.to_csv(output_dir / "demo_movies.csv", index=False)
    print(f"Wrote {output_dir / 'demo_ratings.csv'} and {output_dir / 'demo_movies.csv'}")
    return ratings, movies


if __name__ == "__main__":
    generate_demo_data()
