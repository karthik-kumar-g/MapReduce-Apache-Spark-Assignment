import os
from pyspark.sql import SparkSession, Row
from pyspark.sql.functions import regexp_extract, col, trim, when, length, first

# -------------------------------
# Step 1: Initialize Spark
# -------------------------------
spark = SparkSession.builder \
    .appName("GutenbergBooksAnalysis") \
    .getOrCreate()

# -------------------------------
# Step 2: Load all text files manually
# -------------------------------
folder_path = "/Users/karthik/MapReduce and Apache Spark/D184MB"  # change to your folder
rows = []

for file in os.listdir(folder_path):
    if file.endswith(".txt"):
        with open(os.path.join(folder_path, file), "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
            rows.append(Row(file_name=file, text=text))

books_df = spark.createDataFrame(rows)

# -------------------------------
# Step 3: Extract metadata
# -------------------------------
metadata_df = books_df.select(
    "file_name",
    trim(regexp_extract("text", r"\*{4}The Project Gutenberg Etext of (.+?)\*{4}", 1)).alias("title"),
    trim(regexp_extract("text", r"([A-Za-z]+,\s+\d{4})", 1)).alias("release_date"),
    when(regexp_extract("text", r"Language:\s*(.*)", 1) != "",
         regexp_extract("text", r"Language:\s*(.*)", 1)).otherwise("English").alias("language"),
    when(regexp_extract("text", r"Character set encoding:\s*(.*)", 1) != "",
         regexp_extract("text", r"Character set encoding:\s*(.*)", 1)).otherwise("ASCII").alias("encoding")
)

# -------------------------------
# Step 4: Analysis
# -------------------------------

# 4a: Count books released each year
metadata_df = metadata_df.withColumn("year", regexp_extract(col("release_date"), r"(\d{4})", 1))
books_per_year = metadata_df.groupBy("year").count().orderBy("year")

# 4b: Most common language
language_count = metadata_df.groupBy("language").count().orderBy(col("count").desc())
most_common_language = language_count.first()["language"]

# 4c: Average title length
metadata_df = metadata_df.withColumn("title_length", length(col("title")))
avg_title_length = metadata_df.selectExpr("avg(title_length) as avg_length").first()["avg_length"]

# -------------------------------
# Step 5: Print all results at once
# -------------------------------
print("\n=== Number of books released each year ===")
books_per_year.show(truncate=False)

print("\n=== Most common language ===")
print(most_common_language)

print("\n=== Average title length (characters) ===")
print(avg_title_length)

# Stop Spark
spark.stop()
