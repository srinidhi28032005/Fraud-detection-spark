
var reader = spark.read
reader = reader.option("header", "true")
reader = reader.option("inferSchema", "true")
val df = reader.csv("hdfs://localhost:9000/user/srini/data.csv")
df.printSchema()
println(s"Total rows: ${df.count()}")
df.show(20, truncate = false)
val df_sample = df.sample(withReplacement = false, fraction = 0.1, seed = 42)
println(s"Sampled rows: ${df_sample.count()}")
val Array(train, test) = df_sample.randomSplit(Array(0.8, 0.2), seed = 42)
println(s"Train rows: ${train.count()}, Test rows: ${test.count()}")
train.cache()
test.cache()




import org.apache.spark.ml.feature.{StringIndexer, VectorAssembler}
import org.apache.spark.ml.evaluation.{BinaryClassificationEvaluator, MulticlassClassificationEvaluator}
import org.apache.spark.sql.functions._
import org.apache.spark.ml.{Pipeline, PipelineModel}

// Columns to use
val categoricalCols = Array("category", "gender", "state")
val numericCols = Array(
  "amt", "lat", "long", "city_pop",
  "customer_num_trans_1_day", "customer_num_trans_7_day", "customer_num_trans_30_day",
  "customer_avg_amout_1_day", "customer_avg_amount_7_day", "customer_avg_amount_30_day"
)

// Encode categoricals
val indexers = categoricalCols.map { c =>
  new StringIndexer().setInputCol(c).setOutputCol(s"${c}_idx").setHandleInvalid("keep")
}

// Assemble features
val assembler = new VectorAssembler()
  .setInputCols(numericCols ++ categoricalCols.map(_ + "_idx"))
  .setOutputCol("features")
  .setHandleInvalid("skip")

// Small sample for performance
val df_sample = df.sample(false, 0.05, 42)
val Array(train, test) = df_sample.randomSplit(Array(0.8, 0.2), seed = 42)
train.cache(); test.cache()

// Evaluation function
def evaluateModel(name: String, preds: org.apache.spark.sql.DataFrame): Unit = {
  val aucEval = new BinaryClassificationEvaluator().setLabelCol("is_fraud").setMetricName("areaUnderROC")
  val accEval = new MulticlassClassificationEvaluator().setLabelCol("is_fraud").setMetricName("accuracy")
  val precEval = new MulticlassClassificationEvaluator().setLabelCol("is_fraud").setMetricName("weightedPrecision")
  val recEval = new MulticlassClassificationEvaluator().setLabelCol("is_fraud").setMetricName("weightedRecall")
  val f1Eval = new MulticlassClassificationEvaluator().setLabelCol("is_fraud").setMetricName("f1")

  println(s"\n📊 Evaluation Metrics for $name:")
  println(f"AUC = ${aucEval.evaluate(preds)}%.3f")
  println(f"Accuracy = ${accEval.evaluate(preds)}%.3f")
  println(f"Precision = ${precEval.evaluate(preds)}%.3f")
  println(f"Recall = ${recEval.evaluate(preds)}%.3f")
  println(f"F1 Score = ${f1Eval.evaluate(preds)}%.3f")
}




import org.apache.spark.ml.classification.LogisticRegression

val lr = new LogisticRegression()
  .setLabelCol("is_fraud")
  .setFeaturesCol("features")
  .setMaxIter(20)
  .setRegParam(0.01)

val lrPipeline = new Pipeline().setStages(indexers ++ Array(assembler, lr))
val lrModel = lrPipeline.fit(train)
val lrPred = lrModel.transform(test)

evaluateModel("Logistic Regression", lrPred)


import org.apache.spark.ml.feature.{StringIndexer, OneHotEncoder, VectorAssembler, MinMaxScaler}
import org.apache.spark.ml.classification.NaiveBayes
import org.apache.spark.ml.{Pipeline, PipelineModel}

// --- 1️⃣ Non-negative numeric columns (keep lat/long but rescale later)
val nbNumeric = Array(
  "amt","lat","long","city_pop",
  "customer_num_trans_1_day","customer_num_trans_7_day","customer_num_trans_30_day",
  "customer_avg_amout_1_day","customer_avg_amount_7_day","customer_avg_amount_30_day"
)
val nbCats = Array("category","gender","state")

// --- 2️⃣ Encode categoricals
val nbIndexers = nbCats.map(c => new StringIndexer()
  .setInputCol(c).setOutputCol(s"${c}_idx").setHandleInvalid("keep"))
val nbEncoders = nbCats.map(c => new OneHotEncoder()
  .setInputCol(s"${c}_idx").setOutputCol(s"${c}_oh"))

// --- 3️⃣ Assemble numeric + encoded categoricals
val nbAssemblerRaw = new VectorAssembler()
  .setInputCols(nbNumeric ++ nbCats.map(_ + "_oh"))
  .setOutputCol("raw_features")
  .setHandleInvalid("keep")

// --- 4️⃣ Scale everything into [0,1] range (no negatives left!)
val scaler = new MinMaxScaler()
  .setInputCol("raw_features")
  .setOutputCol("features")

// --- 5️⃣ Define the Naive Bayes classifier
val nb = new NaiveBayes()
  .setLabelCol("is_fraud")
  .setFeaturesCol("features")
  .setModelType("multinomial")
  .setSmoothing(1.0)

// --- 6️⃣ Build and fit pipeline
val nbPipeline = new Pipeline().setStages(nbIndexers ++ nbEncoders ++ Array(nbAssemblerRaw, scaler, nb))
val nbModel = nbPipeline.fit(train)
val nbPred = nbModel.transform(test)

// --- 7️⃣ Evaluate
val nbMetrics = evaluateModel("Naive Bayes", nbPred)

spark.conf.set("spark.executor.memory", "3g")
spark.conf.set("spark.driver.memory", "4g")
spark.conf.set("spark.storage.memoryFraction", "0.3")
import org.apache.spark.ml.classification.RandomForestClassifier
import org.apache.spark.ml.Pipeline

// 🪶 Light RF config to prevent OOM
val rf = new RandomForestClassifier()
  .setLabelCol("is_fraud")
  .setFeaturesCol("features")
  .setNumTrees(20)         // reduce number of trees
  .setMaxDepth(8)          // limit depth
  .setMaxBins(64)          // smaller bin count
  .setSubsamplingRate(0.7) // use 70% of data per tree

val rfPipeline = new Pipeline().setStages(indexers ++ Array(assembler, rf))
val rfModel = rfPipeline.fit(train)
val rfPred = rfModel.transform(test)
val rfMetrics = evaluateModel("Random Forest", rfPred)








import org.apache.spark.sql.functions.monotonically_increasing_id
import org.apache.spark.ml.evaluation.{BinaryClassificationEvaluator, MulticlassClassificationEvaluator}

// Function to get evaluation metrics as a Map
def getMetrics(preds: org.apache.spark.sql.DataFrame, modelName: String): Map[String, Double] = {
  println(s"Computing metrics for $modelName...")
  val aucEval = new BinaryClassificationEvaluator()
    .setLabelCol("is_fraud")
    .setMetricName("areaUnderROC")
    .setNumBins(100) // Reduce bins for faster AUC computation
  val accEval = new MulticlassClassificationEvaluator()
    .setLabelCol("is_fraud")
    .setMetricName("accuracy")
  val precEval = new MulticlassClassificationEvaluator()
    .setLabelCol("is_fraud")
    .setMetricName("weightedPrecision")
  val recEval = new MulticlassClassificationEvaluator()
    .setLabelCol("is_fraud")
    .setMetricName("weightedRecall")
  val f1Eval = new MulticlassClassificationEvaluator()
    .setLabelCol("is_fraud")
    .setMetricName("f1")

  Map(
    "AUC" -> aucEval.evaluate(preds),
    "Accuracy" -> accEval.evaluate(preds),
    "Precision" -> precEval.evaluate(preds),
    "Recall" -> recEval.evaluate(preds),
    "F1 Score" -> f1Eval.evaluate(preds)
  )
}
val smallTest = test.sample(false, 0.1, 42).limit(1000).cache() // Sample 10% of test, max 1000 rows
println(s"Small test set size: ${smallTest.count()} rows")

// Recompute predictions on the smaller test set
val lrPredSmall = lrModel.transform(smallTest)
val nbPredSmall = nbModel.transform(smallTest)
val rfPredSmall = rfModel.transform(smallTest)

// Compute metrics for each model on the smaller test set
val lrMetrics = getMetrics(lrPredSmall, "Logistic Regression")
val nbMetrics = getMetrics(nbPredSmall, "Naive Bayes")
val rfMetrics = getMetrics(rfPredSmall, "Random Forest")

// Create a DataFrame for the metrics table
val metricsData = Seq(
  ("Logistic Regression", lrMetrics("AUC"), lrMetrics("Accuracy"), lrMetrics("Precision"), lrMetrics("Recall"), lrMetrics("F1 Score")),
  ("Naive Bayes", nbMetrics("AUC"), nbMetrics("Accuracy"), nbMetrics("Precision"), nbMetrics("Recall"), nbMetrics("F1 Score")),
  ("Random Forest", rfMetrics("AUC"), rfMetrics("Accuracy"), rfMetrics("Precision"), rfMetrics("Recall"), rfMetrics("F1 Score"))
)

val metricsDF = spark.createDataFrame(metricsData).toDF("Model", "AUC", "Accuracy", "Precision", "Recall", "F1 Score")

// Show the metrics table
println("Evaluation Metrics for All Models:")
metricsDF.show(false)


