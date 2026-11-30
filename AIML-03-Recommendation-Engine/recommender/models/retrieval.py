from __future__ import annotations

import os
from typing import Sequence

# TensorFlow Recommenders 0.7 uses the Keras 2 compatibility API on TF 2.16+.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf
import tensorflow_recommenders as tfrs


class UserTower(tf.keras.Model):
    def __init__(self, user_vocabulary: list[str], embedding_dim: int = 64):
        super().__init__()
        self.network = tf.keras.Sequential([
            tf.keras.layers.StringLookup(vocabulary=user_vocabulary, mask_token=None),
            tf.keras.layers.Embedding(len(user_vocabulary) + 1, embedding_dim),
            tf.keras.layers.Dense(embedding_dim, activation="relu"),
            tf.keras.layers.Dense(embedding_dim),
        ])

    def call(self, user_id: tf.Tensor) -> tf.Tensor:
        user_id = tf.convert_to_tensor(user_id)
        is_scalar = (user_id.shape.rank == 0)
        if is_scalar:
            user_id = tf.reshape(user_id, [1])
        embeddings = self.network(user_id)
        normalized = tf.math.l2_normalize(embeddings, axis=-1)
        if is_scalar:
            return tf.squeeze(normalized, axis=0)
        return normalized


class ItemTower(tf.keras.Model):
    def __init__(self, item_vocabulary: list[str], item_genres: dict[str, str], embedding_dim: int = 64):
        super().__init__()
        self.id_network = tf.keras.Sequential([
            tf.keras.layers.StringLookup(vocabulary=item_vocabulary, mask_token=None),
            tf.keras.layers.Embedding(len(item_vocabulary) + 1, embedding_dim),
        ])
        clean_genres = {str(k): (str(v) if v else "unknown") for k, v in item_genres.items()}
        genre_vocabulary = sorted({g for g in clean_genres.values() if g} | {"unknown"})
        self.genre_lookup = tf.keras.layers.StringLookup(vocabulary=genre_vocabulary, mask_token=None)
        self.genre_embedding = tf.keras.layers.Embedding(len(genre_vocabulary) + 1, embedding_dim // 2)
        keys = tf.constant(item_vocabulary, dtype=tf.string)
        values = tf.constant([clean_genres.get(item, "unknown") for item in item_vocabulary], dtype=tf.string)
        self.genre_by_item = tf.lookup.StaticHashTable(
            tf.lookup.KeyValueTensorInitializer(keys, values), default_value="unknown"
        )
        self.network = tf.keras.Sequential([
            tf.keras.layers.Dense(embedding_dim, activation="relu"),
            tf.keras.layers.Dense(embedding_dim),
        ])

    def call(self, movie_id: tf.Tensor) -> tf.Tensor:
        movie_id = tf.convert_to_tensor(movie_id)
        is_scalar = (movie_id.shape.rank == 0)
        if is_scalar:
            movie_id = tf.reshape(movie_id, [1])
        item_embedding = self.id_network(movie_id)
        genre_embedding = self.genre_embedding(self.genre_lookup(self.genre_by_item.lookup(movie_id)))
        concat = tf.concat([item_embedding, genre_embedding], axis=-1)
        normalized = tf.math.l2_normalize(self.network(concat), axis=-1)
        if is_scalar:
            return tf.squeeze(normalized, axis=0)
        return normalized


class RetrievalModel(tfrs.models.Model):
    def __init__(
        self,
        user_model: UserTower,
        item_model: ItemTower,
        candidates: tf.data.Dataset,
        ks: Sequence[int] = (10, 50, 100),
    ):
        super().__init__()
        self.user_model = user_model
        self.item_model = item_model
        self.task = tfrs.tasks.Retrieval(
            metrics=tfrs.metrics.FactorizedTopK(
                candidates=candidates.batch(1024).map(self.item_model),
                ks=ks,
            )
        )

    def compute_loss(self, features: dict[str, tf.Tensor], training=False) -> tf.Tensor:
        return self.task(
            self.user_model(features["userId"]),
            self.item_model(features["movieId"]),
        )
