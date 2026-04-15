import sys
import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, expr
from pyspark.sql.types import StructType, StructField, StringType, ArrayType, FloatType

# --- FIX LỖI WINDOWS HADOOP ---
hadoop_path = r"C:\hadoop" 
os.environ["HADOOP_HOME"] = hadoop_path
os.environ["PATH"] += os.pathsep + os.path.join(hadoop_path, "bin")
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

# TÁCH RIÊNG HÀM TÍNH KHOẢNG CÁCH EUCLIDEAN
DISTANCE_EXPR = """
case
  when hidden_state is null or size(hidden_state) = 0 then 0.0
  when element_at(hidden_state, 1) is null or size(element_at(hidden_state, 1)) = 0 then 0.0
  else sqrt(aggregate(element_at(hidden_state, 1), 0D, (acc, x) -> acc + x * x))
end
"""

# NGƯỠNG CẢNH BÁO (Bạn hãy chỉnh số này sau khi nhìn thấy bảng console)
THRESHOLD = 300.0

def process_stream():
    spark = SparkSession.builder \
        .appName("RealTimeMechanisticMonitoring") \
        .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1") \
        .config("spark.sql.shuffle.partitions", "2") \
        .getOrCreate()

    schema = StructType([
        StructField("layer_name", StringType(), True),
        StructField("hidden_state", ArrayType(ArrayType(FloatType())), True)
    ])

    df = spark \
        .readStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", "localhost:9092") \
        .option("subscribe", "llm_latent_states") \
        .option("startingOffsets", "latest") \
        .load()

    parsed_df = df.select(
        from_json(col("value").cast("string"), schema).alias("data")
    ).select("data.*")

    # 1. Tính toán khoảng cách thành 1 cột riêng
    evaluated_df = parsed_df.withColumn("distance", expr(DISTANCE_EXPR))
    
    # 2. Đánh giá rủi ro dựa trên ngưỡng
    final_df = evaluated_df.withColumn("is_critical_risk", col("distance") > THRESHOLD)

    # ========================================================
    # SINK 1: IN RA MÀN HÌNH ĐỂ KHA DỄ DÀNG CÂN CHỈNH (CALIBRATION)
    # ========================================================
    console_query = final_df.select("layer_name", "distance", "is_critical_risk") \
        .writeStream \
        .format("console") \
        .outputMode("append") \
        .start()

    # ========================================================
    # SINK 2: ĐẨY CẢNH BÁO SANG KAFKA NHƯ CŨ
    # ========================================================
    alert_df = final_df.filter(col("is_critical_risk") == True)
    
    kafka_query = alert_df \
        .selectExpr("CAST(layer_name AS STRING) AS key", "to_json(struct(*)) AS value") \
        .writeStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", "localhost:9092") \
        .option("topic", "kill_switch_alerts") \
        .option("checkpointLocation", "./spark_checkpoints") \
        .start()

    print(" Spark Streaming is running and monitoring LLM latent states...")
    
    # Giữ cho cả 2 luồng (màn hình và Kafka) cùng chạy
    spark.streams.awaitAnyTermination()

if __name__ == "__main__":
    process_stream()