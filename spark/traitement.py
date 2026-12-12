import os
import sys
import time

# Forcer Python et l'adresse locale pour éviter le blocage sous Windows
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

debut = time.time()

spark = SparkSession.builder \
    .appName("SurveillanceHopital") \
    .master("local[1]") \
    .config("spark.driver.host", "127.0.0.1") \
    .config("spark.driver.bindAddress", "127.0.0.1") \
    .config("spark.sql.shuffle.partitions", "2") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 1. Lecture des événements JSON
df = spark.read.json("data/events.jsonl")
nb_events = df.count()

# 2. Agrégation par zone et par fenêtre d'une minute
agg_df = df.withColumn("minute", F.date_trunc("minute", F.col("timestamp"))) \
    .groupBy("zone", "minute") \
    .agg(
        F.sum("persons").alias("total_personnes"),
        F.sum("no_mask").alias("total_sans_masque"),
        F.sum("bad_mask").alias("total_mal_porte"),
        F.sum("violations").alias("total_violations")
    )

# 3. Calcul du taux de conformité et des alertes
res_df = agg_df.withColumn(
    "taux_conformite",
    F.when(F.col("total_personnes") > 0,
           F.round(1 - (F.col("total_sans_masque") + F.col("total_mal_porte")) / F.col("total_personnes"), 2)
    ).otherwise(1.0)
).withColumn(
    "alerte",
    F.when((F.col("taux_conformite") < 0.70) | (F.col("total_violations") > 3), "OUI").otherwise("NON")
)

# 4. Affichage et sauvegarde via Pandas (évite le bug winutils.exe sous Windows)
res_df.show(truncate=False)
pdf = res_df.toPandas()
pdf.to_parquet("data/agregats.parquet", index=False)

duree = round(time.time() - debut, 2)
print(f"--- METRIQUES POUR LE RAPPORT (Section 4.3) ---")
print(f"Nombre d'événements traités : {nb_events}")
print(f"Temps de traitement Spark   : {duree} s")
print(f"Débit (événements/seconde)  : {round(nb_events / duree, 2)}")

spark.stop()
