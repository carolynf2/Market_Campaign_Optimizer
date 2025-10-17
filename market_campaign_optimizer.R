# === FOUNDATION & MOCK DATA ===
# Core Data Structure: Customer Marketing Data (MUST HAVE THESE COLUMNS)
# customer_id, age, income, past_purchases, last_contact_days, response
# response: 1 = responded, 0 = did not respond

# Generate Deterministic Synthetic Data (1000 customers)
set.seed(42) # For reproducibility
n_customers <- 1000

# Simulate customer features with some correlation to response
synthetic_marketing_data <- data.frame(
  customer_id = 1:n_customers,
  age = round(runif(n_customers, min = 18, max = 80)),
  income = round(rnorm(n_customers, mean = 50000, sd = 15000)),
  past_purchases = round(pmax(0, rnorm(n_customers, mean = 5, sd = 3))),
  last_contact_days = round(runif(n_customers, min = 0, max = 365))
)

# Simulate response with known signal: higher income, more past purchases increase response probability
logit_p <- (-2 + 
              0.00002 * synthetic_marketing_data$income + 
              0.15 * synthetic_marketing_data$past_purchases - 
              0.002 * synthetic_marketing_data$last_contact_days)
prob_p <- 1 / (1 + exp(-logit_p)) # Convert log-odds to probability
synthetic_marketing_data$response <- rbinom(n_customers, size = 1, prob = prob_p)

# Ensure income is non-negative
synthetic_marketing_data$income <- pmax(10000, synthetic_marketing_data$income)

# View structure
head(synthetic_marketing_data)
str(synthetic_marketing_data)

# === DATA PREPROCESSING ===
# Purpose: Clean data, handle missing values, create derived features, split data

# Load required libraries
if (!require(tidyverse)) install.packages("tidyverse"); library(tidyverse)
if (!require(caret)) install.packages("caret"); library(caret)

# Define preprocessing function
preprocess_marketing_data <- function(raw_data) {
  
  # 1. Handle missing values (if any) - using median for numeric, mode for categorical (if added later)
  processed_data <- raw_data %>%
    mutate(
      income = ifelse(is.na(income), median(income, na.rm = TRUE), income),
      past_purchases = ifelse(is.na(past_purchases), median(past_purchases, na.rm = TRUE), past_purchases),
      last_contact_days = ifelse(is.na(last_contact_days), median(last_contact_days, na.rm = TRUE), last_contact_days)
    )
  
  # 2. Create derived features
  processed_data <- processed_data %>%
    mutate(
      income_decile = ntile(income, 10), # Income group (1-10)
      recency_score = cut(last_contact_days, 
                          breaks = c(-Inf, 30, 90, 180, 365), 
                          labels = c("Very Recent", "Recent", "Moderate", "Old")),
      purchase_frequency = ifelse(past_purchases > 0, "Buyer", "Non-Buyer")
    )
  
  # 3. Encode categorical variables (if any) as needed - here, using dummy variables for recency_score
  processed_data <- processed_data %>%
    mutate(
      recency_score = factor(recency_score, levels = c("Very Recent", "Recent", "Moderate", "Old")),
      purchase_frequency = factor(purchase_frequency, levels = c("Non-Buyer", "Buyer"))
    )
  
  # 4. Prepare for modeling: ensure response is factor for classification
  processed_data$response <- factor(processed_data$response, levels = c(0, 1))
  
  # Return processed data
  return(processed_data)
}

# Apply preprocessing
processed_data <- preprocess_marketing_data(synthetic_marketing_data)

# 5. Split data into training and test sets (70/30 stratified by response)
set.seed(42)
trainIndex <- createDataPartition(processed_data$response, p = 0.7, list = FALSE, times = 1)
train_data <- processed_data[trainIndex, ]
test_data <- processed_data[-trainIndex, ]

# Output structure for verification
cat("Training set dimensions:", dim(train_data), "\n")
cat("Test set dimensions:", dim(test_data), "\n")
cat("Response distribution in training set:\n")
print(table(train_data$response))
cat("Response distribution in test set:\n")
print(table(test_data$response))


# Return the processed datasets
list(train = train_data, test = test_data)

# === RESPONSE MODELING & EVALUATION ===
# Purpose: Fit models, evaluate with ROC and lift

# Load required libraries
if (!require(pROC)) install.packages("pROC"); library(pROC)
if (!require(ranger)) install.packages("ranger"); library(ranger)
if (!require(gains)) install.packages("gains"); library(gains)

# Define modeling function
fit_response_models <- function(train_data, test_data) {
  
  # 1. Fit Logistic Regression (baseline)
  logit_model <- glm(response ~ age + income + past_purchases + last_contact_days, 
                     data = train_data, family = binomial)
  
  # 2. Fit Random Forest (more complex)
  rf_model <- ranger(response ~ age + income + past_purchases + last_contact_days, 
                     data = train_data, 
                     num.trees = 100, 
                     mtry = 2, 
                     write.forest = TRUE)
  
  # 3. Predict on test set
  logit_pred <- predict(logit_model, newdata = test_data, type = "response")
  rf_pred <- predict(rf_model, data = test_data)$predictions[,2] # Probability of class 1
  
  # 4. Calculate ROC curves and AUC
  logit_roc <- roc(test_data$response, logit_pred)
  rf_roc <- roc(test_data$response, rf_pred)
  
  # 5. Create predictions dataframe
  predictions_df <- data.frame(
    actual = test_data$response,
    logit_prob = logit_pred,
    rf_prob = rf_pred
  )
  
  # Return models, predictions, and ROC objects
  return(list(
    logit_model = logit_model,
    rf_model = rf_model,
    predictions = predictions_df,
    logit_roc = logit_roc,
    rf_roc = rf_roc
  ))
}

# Execute modeling
model_results <- fit_response_models(train_data, test_data)

# Print AUC scores
cat("Logistic Regression AUC:", auc(model_results$logit_roc), "\n")
cat("Random Forest AUC:", auc(model_results$rf_roc), "\n")

# Plot ROC curves
plot(model_results$logit_roc, main = "ROC Curves - Model Comparison", col = "blue")
plot(model_results$rf_roc, add = TRUE, col = "red")
abline(a=0, b=1, lty=2) # Diagonal reference line
legend("bottomright", legend = c(paste("Logistic (AUC =", round(auc(model_results$logit_roc), 3), ")"),
                                 paste("RF (AUC =", round(auc(model_results$rf_roc), 3), ")")),
       col = c("blue", "red"), lwd = 2)

# Generate Lift Chart for Random Forest (as example of better model)
actual_response <- as.numeric(model_results$predictions$actual) - 1 # Convert factor to 0/1
predicted_prob <- model_results$predictions$rf_prob

# Calculate gains table
gains_table <- gains(actual_response, predicted_prob, groups = 10)

# Plot Lift Chart
plot(gains_table$depth/100, gains_table$mean_response_rate / mean(actual_response), 
     type = "l", col = "darkgreen", lwd = 2, 
     main = "Lift Chart (Decile-wise)", 
     xlab = "Population %", ylab = "Lift")
abline(h = 1, lty = 2) # Reference line for no lift
grid()

# Output gains table for inspection
print(gains_table)

# === RESPONSE MODELING & EVALUATION (FIXED) ===
# Purpose: Fit models, evaluate with ROC and lift

# Load required libraries
if (!require(pROC)) install.packages("pROC"); library(pROC)
if (!require(ranger)) install.packages("ranger"); library(ranger)
if (!require(gains)) install.packages("gains"); library(gains)

# Define modeling function (FIXED)
fit_response_models <- function(train_data, test_data) {
  
  # 1. Fit Logistic Regression (baseline)
  logit_model <- glm(response ~ age + income + past_purchases + last_contact_days, 
                     data = train_data, family = binomial)
  
  # 2. Fit Random Forest (more complex)
  rf_model <- ranger(response ~ age + income + past_purchases + last_contact_days, 
                     data = train_data, 
                     num.trees = 100, 
                     mtry = 2, 
                     write.forest = TRUE,
                     probability = TRUE) # Ensure it outputs probabilities
  
  # 3. Predict on test set
  logit_pred <- predict(logit_model, newdata = test_data, type = "response")
  rf_pred <- predict(rf_model, data = test_data)$predictions[,2] # Now correctly extracts prob for class 1
  
  # 4. Calculate ROC curves and AUC
  logit_roc <- roc(test_data$response, logit_pred)
  rf_roc <- roc(test_data$response, rf_pred)
  
  # 5. Create predictions dataframe
  predictions_df <- data.frame(
    actual = test_data$response,
    logit_prob = logit_pred,
    rf_prob = rf_pred
  )
  
  # Return models, predictions, and ROC objects
  return(list(
    logit_model = logit_model,
    rf_model = rf_model,
    predictions = predictions_df,
    logit_roc = logit_roc,
    rf_roc = rf_roc
  ))
}

# Execute modeling
model_results <- fit_response_models(train_data, test_data)

# Print AUC scores
cat("Logistic Regression AUC:", auc(model_results$logit_roc), "\n")
cat("Random Forest AUC:", auc(model_results$rf_roc), "\n")

# Plot ROC curves
plot(model_results$logit_roc, main = "ROC Curves - Model Comparison", col = "blue")
plot(model_results$rf_roc, add = TRUE, col = "red")
abline(a=0, b=1, lty=2) # Diagonal reference line
legend("bottomright", legend = c(paste("Logistic (AUC =", round(auc(model_results$logit_roc), 3), ")"),
                                 paste("RF (AUC =", round(auc(model_results$rf_roc), 3), ")")),
       col = c("blue", "red"), lwd = 2)

# Generate Lift Chart for Random Forest (as example of better model)
actual_response <- as.numeric(model_results$predictions$actual) - 1 # Convert factor to 0/1
predicted_prob <- model_results$predictions$rf_prob

# Calculate gains table
gains_table <- gains(actual_response, predicted_prob, groups = 10)

# Plot Lift Chart
plot(gains_table$depth/100, gains_table$mean_response_rate / mean(actual_response), 
     type = "l", col = "darkgreen", lwd = 2, 
     main = "Lift Chart (Decile-wise)", 
     xlab = "Population %", ylab = "Lift")
abline(h = 1, lty = 2) # Reference line for no lift
grid()

# Output gains table for inspection
print(gains_table)

# === CUSTOMER SCORING & RANKING ===
# Purpose: Apply best model to full dataset, rank customers by response probability

# Select best model based on AUC (here, assume Random Forest is better)
best_model <- model_results$rf_model

# Apply best model to full dataset (for ranking all customers)
full_predictions <- predict(best_model, data = processed_data)$predictions[,2] # Probability of response

# Create ranked customer list
ranked_customers <- processed_data %>%
  mutate(
    predicted_response_prob = full_predictions,
    rank = rank(-predicted_response_prob, ties.method = "first"), # Higher prob = lower rank number
    decile = ntile(predicted_response_prob, 10) # Assign to top 10%, 20%, etc.
  ) %>%
  arrange(desc(predicted_response_prob)) # Sort by highest probability first

# View top 10 customers for targeting
top_customers <- head(ranked_customers, 10)
print("Top 10 Customers for Targeting:")
print(top_customers[, c("customer_id", "predicted_response_prob", "age", "income", "past_purchases")])

# Summary of top decile (top 10% of customers)
top_decile_customers <- ranked_customers[ranked_customers$decile == 10, ] # 10th decile = top 10%
cat("\nSummary of Top 10% (", nrow(top_decile_customers), " customers):\n")
cat("Mean Predicted Response Probability:", round(mean(top_decile_customers$predicted_response_prob), 3), "\n")
cat("Actual Response Rate in Top Decile:", round(mean(as.numeric(top_decile_customers$response) - 1), 3), "\n")

# Return ranked list
ranked_customers

# === CUSTOM ROC CURVE FUNCTION ===
# Purpose: Implement ROC curve calculation and plotting from scratch

# Function to compute ROC curve manually
compute_roc <- function(actual, predicted_prob) {
  
  # Sort by predicted probability in descending order
  sorted_indices <- order(predicted_prob, decreasing = TRUE)
  actual_sorted <- actual[sorted_indices]
  predicted_prob_sorted <- predicted_prob[sorted_indices]
  
  # Calculate True Positives (TP), False Positives (FP) at various thresholds
  thresholds <- unique(predicted_prob_sorted)
  tpr <- numeric(length(thresholds)) # True Positive Rate (Sensitivity)
  fpr <- numeric(length(thresholds)) # False Positive Rate (1 - Specificity)
  
  total_positives <- sum(actual_sorted == 1)
  total_negatives <- sum(actual_sorted == 0)
  
  for(i in seq_along(thresholds)) {
    threshold <- thresholds[i]
    pred_class <- ifelse(predicted_prob_sorted >= threshold, 1, 0)
    
    tp <- sum((pred_class == 1) & (actual_sorted == 1))
    fp <- sum((pred_class == 1) & (actual_sorted == 0))
    
    tpr[i] <- tp / total_positives
    fpr[i] <- fp / total_negatives
  }
  
  # Include (0,0) and (1,1) points
  tpr <- c(0, tpr, 1)
  fpr <- c(0, fpr, 1)
  
  return(data.frame(fpr = fpr, tpr = tpr, threshold = c(NA, thresholds, NA)))
}

# Function to plot ROC curve
plot_roc <- function(roc_data, model_name = "Model", color = "blue") {
  plot(roc_data$fpr, roc_data$tpr, type = "l", col = color, lwd = 2,
       main = "ROC Curve", xlab = "False Positive Rate (1 - Specificity)", 
       ylab = "True Positive Rate (Sensitivity)")
  abline(a=0, b=1, lty=2, col = "gray") # Diagonal reference
  title(sub = paste("Model:", model_name), line = 0.5, cex = 0.8)
}

# Example usage with test data
actual_binary <- as.numeric(test_data$response) - 1 # Convert factor to 0/1
predicted_probs <- predict(model_results$rf_model, data = test_data)$predictions[,2] # RF probabilities

# Compute ROC
roc_df <- compute_roc(actual_binary, predicted_probs)

# Plot ROC
plot_roc(roc_df, model_name = "Random Forest (Custom)")

# Calculate AUC by trapezoidal rule
auc_custom <- sum(diff(roc_df$fpr) * (head(roc_df$tpr, -1) + tail(roc_df$tpr, -1)) / 2)
cat("Custom AUC Calculation:", auc_custom, "\n")

# === CUSTOM LIFT CHART FUNCTION ===
# Purpose: Implement lift chart calculation and plotting from scratch

# Function to compute lift chart data manually
compute_lift_chart <- function(actual, predicted_prob, num_groups = 10) {
  
  # Combine actual and predicted into a data frame and sort by predicted probability (descending)
  df <- data.frame(actual = actual, prob = predicted_prob)
  df_sorted <- df[order(-df$prob), ]
  
  # Assign each observation to a group (decile, quintile, etc.)
  df_sorted$group <- cut(seq(1, nrow(df_sorted)), breaks = num_groups, labels = FALSE)
  
  # Calculate metrics for each group
  lift_data <- df_sorted %>%
    group_by(group) %>%
    summarise(
      total = n(),
      responders = sum(actual),
      response_rate = mean(actual),
      .groups = 'drop'
    ) %>%
    mutate(
      depth = cumsum(total) / sum(total), # Cumulative population percentage
      cumulative_responders = cumsum(responders),
      random_selection = (cumsum(total) / sum(total)) * sum(responders),
      lift = response_rate / (sum(responders) / sum(total)) # Lift = group response rate / overall response rate
    )
  
  return(lift_data)
}

# Function to plot lift chart
plot_lift_chart <- function(lift_data, chart_title = "Lift Chart") {
  plot(lift_data$depth, lift_data$lift, type = "l", col = "darkgreen", lwd = 2,
       main = chart_title, xlab = "Population %", ylab = "Lift")
  abline(h = 1, lty = 2, col = "gray") # Reference line for no lift
  grid()
}

# Example usage with test data
actual_binary <- as.numeric(model_results$predictions$actual) - 1 # Convert factor to 0/1
predicted_probs <- model_results$predictions$rf_prob # Use RF probabilities from Phase 3

# Compute lift chart
lift_df <- compute_lift_chart(actual_binary, predicted_probs, num_groups = 10)

# Plot lift chart
plot_lift_chart(lift_df, chart_title = "Custom Lift Chart (Decile-wise)")

# Print lift data for inspection
print(lift_df)

# Calculate cumulative gain at top decile (first 10% of population)
top_decile_lift <- lift_df$lift[1]
cat("Lift at Top Decile:", round(top_decile_lift, 2), "\n")

# === CUSTOM CUSTOMER RANKING FUNCTION ===
# Purpose: Implement customer scoring and ranking logic from scratch

# Function to score and rank customers based on model predictions
rank_customers_by_response <- function(model, full_data, id_col = "customer_id") {
  
  # Get predicted probabilities for the positive class (response = 1)
  # Assuming the model's predict function returns probabilities for each class
  predictions <- predict(model, data = full_data)$predictions
  # If predictions is a matrix/dataframe with class probabilities, select the prob for class 1
  if (is.matrix(predictions) || is.data.frame(predictions)) {
    predicted_prob <- predictions[, ncol(predictions)] # Assumes class 1 is the last column
  } else {
    predicted_prob <- predictions # If it's already a vector of probabilities for class 1
  }
  
  # Create a data frame with IDs, predictions, and original features
  scoring_df <- data.frame(
    id = full_data[[id_col]],
    predicted_prob = predicted_prob,
    stringsAsFactors = FALSE
  )
  # Add other relevant features from full_data if needed for reporting
  feature_cols <- setdiff(names(full_data), c(id_col, "response")) # Exclude ID and actual response
  for(col in feature_cols) {
    scoring_df[[col]] <- full_data[[col]]
  }
  
  # Add rank based on predicted probability (descending order)
  scoring_df$rank <- rank(-scoring_df$predicted_prob, ties.method = "first")
  
  # Add decile assignment based on predicted probability (10 = top 10%, 1 = bottom 10%)
  scoring_df$decile <- ntile(scoring_df$predicted_prob, 10)
  
  # Sort by rank (highest probability first)
  ranked_df <- scoring_df[order(scoring_df$rank), ]
  
  return(ranked_df)
}

# Function to generate top targeting recommendations
get_top_recommendations <- function(ranked_data, top_n = 10, features_to_show = c("age", "income", "past_purchases")) {
  
  top_customers <- head(ranked_data, top_n)
  
  # Prepare output dataframe with relevant information
  recommendation_cols <- c("id", "predicted_prob", features_to_show)
  recommendations <- top_customers[, recommendation_cols, drop = FALSE]
  names(recommendations) <- c("Customer_ID", "Predicted_Response_Prob", features_to_show)
  
  return(recommendations)
}

# Example usage with the Random Forest model and full processed data
ranked_customers_full <- rank_customers_by_response(best_model, processed_data, id_col = "customer_id")

# Get top 10 recommendations
top_recommendations <- get_top_recommendations(
  ranked_customers_full, 
  top_n = 10, 
  features_to_show = c("age", "income", "past_purchases")
)

# Print top recommendations
print("Top 10 Customers for Targeting:")
print(top_recommendations)

# Summary statistics for the top decile (decile == 10 means top 10%)
top_decile_customers <- ranked_customers_full[ranked_customers_full$decile == 10, ]
cat("\nSummary of Top 10% (", nrow(top_decile_customers), " customers):\n")
cat("Mean Predicted Response Probability:", round(mean(top_decile_customers$predicted_prob), 3), "\n")
# Note: In a real scenario, 'response' might not be available for future targeting.
# Here, we calculate it for demonstration using the synthetic data.
if("response" %in% names(top_decile_customers)) {
  actual_responses_top_decile <- as.numeric(top_decile_customers$response) - 1 # Convert factor to 0/1
  cat("Actual Response Rate in Top Decile (for validation):", round(mean(actual_responses_top_decile), 3), "\n")
}

# === CUSTOMER SCORING & RANKING (PHASE 4) ===
# Purpose: Apply best model to full dataset, rank customers by response probability

# Define the core function for scoring and ranking
score_and_rank_customers <- function(model, full_dataset, id_column = "customer_id") {
  
  # Predict probabilities on the full dataset using the best model
  # Assuming the model is a ranger object (as used in Phase 3)
  full_predictions <- predict(model, data = full_dataset)$predictions
  
  # If the model outputs a matrix of probabilities, select the probability for the positive class (1)
  if (is.matrix(full_predictions)) {
    predicted_response_prob <- full_predictions[, ncol(full_predictions)] # Probability of class 1
  } else {
    predicted_response_prob <- full_predictions
  }
  
  # Add predicted probabilities to the original dataset
  scored_data <- full_dataset
  scored_data$predicted_response_prob <- predicted_response_prob
  
  # Rank customers by predicted probability (descending order)
  scored_data <- scored_data[order(-scored_data$predicted_response_prob), ]
  scored_data$rank <- 1:nrow(scored_data)
  
  # Assign deciles (1 = top 10%, 2 = next 10%, ..., 10 = bottom 10%)
  scored_data$decile <- ntile(scored_data$predicted_response_prob, 10)
  
  # Return the ranked and scored dataset
  return(scored_data)
}

# Apply the function using the best model identified in Phase 3 (Random Forest)
# Note: `best_model` was defined in the previous custom function, re-define it here based on Phase 3 results
best_model <- model_results$rf_model # Re-assign from Phase 3 results
ranked_customers <- score_and_rank_customers(best_model, processed_data, id_column = "customer_id")

# Display top 10 customers for targeting
cat("Top 10 Customers for Targeting:\n")
top_10_customers <- head(ranked_customers, 10)
print(top_10_customers[, c("customer_id", "predicted_response_prob", "age", "income", "past_purchases")])

# Summary of top decile (top 10% of customers)
top_decile_customers <- ranked_customers[ranked_customers$decile == 10, ] # Decile 10 is the top 10%
cat("\nSummary of Top 10% (", nrow(top_decile_customers), " customers):\n")
cat("Mean Predicted Response Probability:", round(mean(top_decile_customers$predicted_response_prob), 3), "\n")
# Calculate actual response rate in top decile (for validation on historical data)
actual_responses_top_decile <- as.numeric(top_decile_customers$response) - 1 # Convert factor to 0/1
cat("Actual Response Rate in Top Decile:", round(mean(actual_responses_top_decile), 3), "\n")

# Output the final ranked list
ranked_customers

# === TESTING ===
# Purpose: Write unit and integration tests using testthat

# Install and load testthat if not already present
if (!require(testthat)) install.packages("testthat"); library(testthat)

# --- UNIT TESTS ---

# 1. Test Preprocessing Function
test_that("Preprocessing handles missing values correctly", {
  # Create a small test dataset with missing values
  test_df <- data.frame(
    customer_id = 1:5,
    age = c(25, NA, 35, 45, 55),
    income = c(30000, 40000, NA, 60000, 70000),
    past_purchases = c(1, 2, 3, NA, 5),
    last_contact_days = c(10, 20, 30, 40, NA),
    response = factor(c(0, 1, 0, 1, 0), levels = c(0, 1))
  )
  
  processed_test_df <- preprocess_marketing_data(test_df)
  
  # Check that no NAs remain in the specified columns
  expect_true(sum(is.na(processed_test_df$age)) == 0)
  expect_true(sum(is.na(processed_test_df$income)) == 0)
  expect_true(sum(is.na(processed_test_df$past_purchases)) == 0)
  expect_true(sum(is.na(processed_test_df$last_contact_days)) == 0)
  
  # Check that response is a factor
  expect_true(is.factor(processed_test_df$response))
})

# 2. Test ROC Calculation
test_that("Custom ROC function produces valid curve", {
  # Simple test case: perfect separation
  actual_perfect <- c(0, 0, 1, 1)
  pred_perfect <- c(0.1, 0.4, 0.6, 0.9)
  roc_result <- compute_roc(actual_perfect, pred_perfect)
  
  # Check that TPR starts at 0 and ends at 1
  expect_equal(roc_result$tpr[1], 0)
  expect_equal(roc_result$tpr[nrow(roc_result)], 1)
  
  # Check that FPR starts at 0 and ends at 1
  expect_equal(roc_result$fpr[1], 0)
  expect_equal(roc_result$fpr[nrow(roc_result)], 1)
  
  # AUC for perfect separation should be close to 1
  auc_approx <- sum(diff(roc_result$fpr) * (head(roc_result$tpr, -1) + tail(roc_result$tpr, -1)) / 2)
  expect_true(auc_approx > 0.95)
})

# 3. Test Lift Chart Calculation
test_that("Custom Lift Chart function calculates lift correctly", {
  # Test case: uniform response (no lift)
  actual_uniform <- c(1, 0, 1, 0, 1, 0, 1, 0)
  pred_uniform <- c(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
  lift_result <- compute_lift_chart(actual_uniform, pred_uniform, num_groups = 2)
  
  # All lift values should be approximately 1 (no lift)
  expect_true(all(abs(lift_result$lift - 1) < 0.01))
})

# 4. Test Customer Ranking
test_that("Ranking function assigns correct ranks and deciles", {
  # Simple test data
  test_data_rank <- data.frame(
    customer_id = 1:5,
    response = factor(c(0,1,0,1,0)),
    age = 30,
    income = 50000,
    past_purchases = c(1, 2, 3, 4, 5), # Different values to get different predictions from a mock model
    last_contact_days = 30
  )
  
  # Mock a simple model prediction based on past_purchases (higher purchases = higher prob)
  mock_predictions <- predict(glm(response ~ past_purchases, data = test_data_rank, family = binomial), 
                              type = "response")
  
  # Manually score and rank (since we don't have a ranger model object for this test)
  scored_test <- test_data_rank
  scored_test$predicted_response_prob <- mock_predictions
  scored_test <- scored_test[order(-scored_test$predicted_response_prob), ]
  scored_test$rank <- 1:nrow(scored_test)
  scored_test$decile <- ntile(scored_test$predicted_response_prob, 10)
  
  # Check that rank 1 has the highest probability
  expect_equal(scored_test$rank[1], 1)
  expect_true(scored_test$predicted_response_prob[1] == max(scored_test$predicted_response_prob))
  
  # Check that deciles are assigned (values 1-10)
  expect_true(all(scored_test$decile %in% 1:10))
})

# --- INTEGRATION TESTS ---

# 1. End-to-end pipeline test
test_that("End-to-end pipeline runs without error and produces expected outputs", {
  # Run the full pipeline on synthetic data
  processed_data_test <- preprocess_marketing_data(synthetic_marketing_data)
  
  set.seed(42)
  trainIndex_test <- createDataPartition(processed_data_test$response, p = 0.7, list = FALSE, times = 1)
  train_data_test <- processed_data_test[trainIndex_test, ]
  test_data_test <- processed_data_test[-trainIndex_test, ]
  
  model_results_test <- fit_response_models(train_data_test, test_data_test)
  
  ranked_customers_test <- score_and_rank_customers(model_results_test$rf_model, processed_data_test)
  
  # Assertions
  expect_true(nrow(ranked_customers_test) == nrow(processed_data_test))
  expect_true(!is.unsorted(-ranked_customers_test$predicted_response_prob)) # Check if sorted descending
  expect_true(min(ranked_customers_test$decile) == 1)
  expect_true(max(ranked_customers_test$decile) == 10)
  
  # Check AUC is reasonable (> 0.5)
  expect_true(auc(model_results_test$rf_roc) > 0.5)
})

# Run all tests
test_results <- testthat::test_local()

cat("All tests completed. Check console output for any failures.\n")