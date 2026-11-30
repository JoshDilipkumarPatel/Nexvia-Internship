"""Spark feature job for MovieLens 25M; all aggregates use interactions before cutoff."""
from __future__ import annotations

import argparse
from pyspark.sql import SparkSession, functions as F, Window


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratings", required=True)
    parser.add_argument("--movies", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    spark = SparkSession.builder.appName("recommender-feature-job").getOrCreate()
    ratings = spark.read.option("header", True).option("inferSchema", True).csv(args.ratings)
    movies = spark.read.option("header", True).option("inferSchema", True).csv(args.movies)
    # Approximate global time quantiles preserve temporal ordering at scale.
    validation_cutoff, test_cutoff = ratings.approxQuantile("timestamp", [0.7, 0.8], 0.001)
    labeled = ratings.withColumn("split", F.when(F.col("timestamp") >= test_cutoff, "test").when(F.col("timestamp") >= validation_cutoff, "validation").otherwise("train"))
    train = labeled.filter("split = 'train'")
    user_features = train.groupBy("userId").agg(
        F.count("movieId").alias("history_length"), F.avg("rating").alias("mean_rating"), F.max("timestamp").alias("last_interaction_ts"),
    )
    item_features = train.groupBy("movieId").agg(
        F.count("userId").alias("interaction_count"), F.avg("rating").alias("mean_rating"), F.max("timestamp").alias("last_interaction_ts"),
    ).join(movies.select("movieId", F.split("genres", "\\|").alias("categories")), "movieId", "left")
    labeled.write.mode("overwrite").partitionBy("split").parquet(f"{args.output}/interactions")
    user_features.write.mode("overwrite").parquet(f"{args.output}/user_features")
    item_features.write.mode("overwrite").parquet(f"{args.output}/item_features")
    spark.stop()


if __name__ == "__main__":
    main()
