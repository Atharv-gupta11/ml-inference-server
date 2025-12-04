package com.atharv.ml;

import org.apache.spark.ml.PipelineModel;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.springframework.web.bind.annotation.*;
import org.springframework.boot.autoconfigure.SpringBootApplication;

import javax.annotation.PostConstruct;
import java.io.Serializable;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

@SpringBootApplication
@RestController
@RequestMapping("/") // Root path for prediction
public class InferenceController implements Serializable {

    // IMPORTANT: Use the exact HDFS path where your model is stored
    private static final String MODEL_HDFS_PATH = "hdfs://localhost:9000/user/atharv/twitter/model/sentiment_lr_model";
    
    private transient PipelineModel model;
    private transient SparkSession predictionSpark;

    @PostConstruct
    public void loadModel() {
        System.out.println("ML Server: Starting Spark session for model loading...");
        
        // This is the dedicated Spark session just for INFERENCE
        this.predictionSpark = SparkSession
                .builder()
                .appName("MLInferenceService")
                .master("local[*]")
                .getOrCreate();

        try {
            this.model = PipelineModel.load(MODEL_HDFS_PATH);
            System.out.println("ML Server: SUCCESS - Spark ML Model loaded from HDFS.");
        } catch (Exception e) {
            System.err.println("ML Server: ERROR - Failed to load model. Check HDFS path.");
            e.printStackTrace();
            System.exit(1); // Fail fast if the model isn't available
        }
    }

    @PostMapping("/predict")
    public Map<String, Object> predictSentiment(@RequestBody Map<String, String> payload) {
        String tweet = payload.get("tweet");
        
        // 1. Create Input DataFrame
        // Note: The Tweet class structure MUST match what your model pipeline expects.
        Dataset<Row> inputData = predictionSpark.createDataFrame(
            Collections.singletonList(new Tweet(tweet)), Tweet.class);

        // 2. Perform Inference
        Dataset<Row> predictionResult = model.transform(inputData);
        
        // 3. Extract Result
        Row resultRow = predictionResult.select("prediction").head();
        double prediction = resultRow.getDouble(0);

        // 4. Map and Return
        String sentiment = (prediction == 0.0) ? "Negative" : "Positive";

        Map<String, Object> response = new HashMap<>();
        response.put("sentiment", sentiment);
        response.put("prediction_raw", prediction); 
        
        return response;
    }
    
    // --- Inner class for Spark DataFrame Schema ---
    // This MUST match the input structure expected by your Spark model pipeline.
    public static class Tweet implements Serializable {
        private String text;
        private double label_raw = 0.0; // Dummy column needed by the model's schema

        public Tweet() {}
        public Tweet(String text) { this.text = text; }
        
        public String getText() { return text; }
        public void setText(String text) { this.text = text; }
        
        public double getLabel_raw() { return label_raw; }
        public void setLabel_raw(double label_raw) { this.label_raw = label_raw; }
    }

    // Spring Boot application entry point
    public static void main(String[] args) {
        org.springframework.boot.SpringApplication.run(InferenceController.class, args);
    }
}
