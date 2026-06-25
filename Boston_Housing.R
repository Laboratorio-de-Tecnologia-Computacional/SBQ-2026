# =========================================================
# 1) IMPORT PACKAGES
# =========================================================

# If necessary, install the packages first:
install.packages(c(
  "mlbench", "tidyverse", "caret", "randomForest",
  "xgboost", "iml", "patchwork", "corrplot",
  "pls", "glmnet",'readr'
))

library(mlbench)
library(tidyverse)
library(caret)
library(randomForest)
library(xgboost)
library(iml)
library(patchwork)
library(corrplot)
library(pls)
library(glmnet)
library(readr)

# =========================================================
# 2) LOAD THE DATASET
# =========================================================

df <- read_csv("F:/SBQ 2026/HousingData.csv")
#view(df)
head(df)

# =========================================================
# 3) INITIAL DATA INSPECTION
# =========================================================

str(df)
dim(df)
names(df)
colSums(is.na(df))
summary(df)

# =========================================================
# 4) DESCRIPTIVE ANALYSIS
# =========================================================

# Descriptive statistics
df %>%
  select(where(is.numeric)) %>%
  summary()

# Histogram of the target variable
ggplot(df, aes(x = MEDV)) +
  geom_histogram(bins = 30, fill = "steelblue", color = "black") +
  labs(
    title = "Distribution of MEDV",
    x = "MEDV",
    y = "Frequency"
  ) +
  theme_minimal()

# Boxplot of the target variable
ggplot(df, aes(y = MEDV)) +
  geom_boxplot(fill = "tomato") +
  labs(
    title = "Boxplot of MEDV",
    y = "MEDV"
  ) +
  theme_minimal()

# Correlation matrix
cor_mat <- df %>%
  select(where(is.numeric)) %>%
  cor(use = "pairwise.complete.obs")

corrplot::corrplot(
  cor_mat,
  method = "color",
  type = "upper",
  tl.cex = 0.7,
  diag = FALSE
)

corrplot::corrplot(
  cor_mat,
  method = "number",
  type = "upper",
  tl.pos = "n",
  cl.pos = "n",
  diag = FALSE,
  number.cex = 0.7,
  col = "black",
  add = TRUE,
  p.mat = ifelse(abs(cor_mat) > 0.7, 0.01, 1),
  sig.level = 0.05,
  insig = "blank"
)

# Important relationships
p1 <- ggplot(df, aes(x = LSTAT, y = MEDV)) +
  geom_point(alpha = 0.6, color = "darkblue") +
  geom_smooth(method = "lm", se = FALSE, color = "red") +
  theme_minimal() +
  labs(title = "LSTAT vs MEDV")

p2 <- ggplot(df, aes(x = RM, y = MEDV)) +
  geom_point(alpha = 0.6, color = "darkgreen") +
  geom_smooth(method = "lm", se = FALSE, color = "red") +
  theme_minimal() +
  labs(title = "RM vs MEDV")

p1 + p2

# =========================================================
# 5) PREPROCESSING
# =========================================================

# Check the number of missing values per column
colSums(is.na(df))

# Convert CHAS to factor
df$CHAS <- as.factor(df$CHAS)

# Function to calculate the mode
mode_function <- function(x) {
  ux <- unique(x[!is.na(x)])
  ux[which.max(tabulate(match(x, ux)))]
}

# Impute numeric variables with the median
numeric_cols <- c("CRIM", "ZN", "INDUS", "NOX", "RM", "AGE",
                  "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT", "MEDV")

for (col in numeric_cols) {
  df[[col]][is.na(df[[col]])] <- median(df[[col]], na.rm = TRUE)
}

# Impute CHAS with the mode
df$CHAS[is.na(df$CHAS)] <- mode_function(df$CHAS)

# Check again
colSums(is.na(df))

# =========================================================
# 6) TRAIN-TEST SPLIT
# =========================================================

set.seed(123)

train_index <- createDataPartition(df$MEDV, p = 0.8, list = FALSE)

train_data <- df[train_index, ]
test_data  <- df[-train_index, ]

x_train <- train_data %>% select(-MEDV)
y_train <- train_data$MEDV

x_test <- test_data %>% select(-MEDV)
y_test <- test_data$MEDV

# =========================================================
# 6.1) DUMMY ENCODING FOR LINEAR MODELS AND XGBOOST
# =========================================================

dummies <- dummyVars(MEDV ~ ., data = train_data)

x_train_dummy <- predict(dummies, newdata = train_data) %>% as.data.frame()
x_test_dummy  <- predict(dummies, newdata = test_data) %>% as.data.frame()

y_train_dummy <- train_data$MEDV
y_test_dummy  <- test_data$MEDV

x_train_matrix <- as.matrix(x_train_dummy)
x_test_matrix  <- as.matrix(x_test_dummy)

# =========================================================
# 7) MODEL 1 - MLR (MULTIPLE LINEAR REGRESSION)
# =========================================================

mlr_model <- lm(MEDV ~ ., data = train_data)

summary(mlr_model)

# Predictions
pred_mlr <- predict(mlr_model, newdata = test_data)

# Metrics
rmse_mlr <- caret::RMSE(pred_mlr, y_test)
mae_mlr  <- caret::MAE(pred_mlr, y_test)
r2_mlr   <- caret::R2(pred_mlr, y_test)

cat("\n===== MLR =====\n")
cat("RMSE:", rmse_mlr, "\n")
cat("MAE :", mae_mlr, "\n")
cat("R2  :", r2_mlr, "\n")

# =========================================================
# 8) MODEL 2 - PLS (PARTIAL LEAST SQUARES)
# =========================================================

set.seed(123)

# The final PLS model will be fixed at 4 latent variables (LVs).
# A preliminary CV model is created only to visualize RMSEP as a function
# of the number of latent variables.

pls_ncomp_max <- min(ncol(x_train_matrix), 10)

pls_model_cv <- plsr(
  y_train_dummy ~ x_train_matrix,
  ncomp = pls_ncomp_max,
  validation = "CV"
)

summary(pls_model_cv)

# RMSEP values from cross-validation
rmsep_pls <- RMSEP(pls_model_cv)

rmsep_df <- data.frame(
  LV = 0:pls_ncomp_max,
  RMSEP = as.numeric(rmsep_pls$val[1, 1, 1:(pls_ncomp_max + 1)])
) %>%
  dplyr::filter(LV > 0)

# Graph: RMSEP versus number of latent variables
# The red vertical line indicates the fixed choice of 4 LVs.
ggplot(rmsep_df, aes(x = LV, y = RMSEP)) +
  geom_line(linewidth = 1) +
  geom_point(size = 2) +
  geom_vline(xintercept = pls_ncomp_fixed, color = "red", linewidth = 1) +
  scale_x_continuous(breaks = rmsep_df$LV) +
  theme_minimal() +
  labs(
    title = "PLS Model Selection Based on RMSEP",
    subtitle = "The red vertical line indicates the selected model with 4 latent variables",
    x = "Number of latent variables",
    y = "RMSEP"
  )

cat("\nNumber of PLS latent variables used:", pls_ncomp_fixed, "\n")

# New PLS model using only 4 latent variables
set.seed(123)
pls_ncomp_fixed <- 4
pls_model <- plsr(
  y_train_dummy ~ x_train_matrix,
  ncomp = pls_ncomp_fixed,
  validation = "CV"
)

summary(pls_model)

# Predictions using exactly 4 latent variables
pred_pls <- predict(pls_model, newdata = x_test_matrix, ncomp = pls_ncomp_fixed)
pred_pls <- as.vector(pred_pls)

# Metrics calculated in the same way as in the original code
rmse_pls <- caret::RMSE(pred_pls, y_test_dummy)
mae_pls  <- caret::MAE(pred_pls, y_test_dummy)
r2_pls   <- caret::R2(pred_pls, y_test_dummy)

cat("\n===== PLS - 4 LATENT VARIABLES =====\n")
cat("RMSE:", rmse_pls, "\n")
cat("MAE :", mae_pls, "\n")
cat("R2  :", r2_pls, "\n")

# =========================================================
# 9) MODEL 3 - LASSO
# =========================================================

set.seed(123)

lasso_cv <- cv.glmnet(
  x = x_train_matrix,
  y = y_train_dummy,
  alpha = 1
)

lasso_model <- glmnet(
  x = x_train_matrix,
  y = y_train_dummy,
  alpha = 1,
  lambda = lasso_cv$lambda.min
)

cat("\nBest lambda for LASSO:", lasso_cv$lambda.min, "\n")

# Predictions
pred_lasso <- predict(lasso_model, newx = x_test_matrix, s = lasso_cv$lambda.min)
pred_lasso <- as.vector(pred_lasso)

# Metrics
rmse_lasso <- caret::RMSE(pred_lasso, y_test_dummy)
mae_lasso  <- caret::MAE(pred_lasso, y_test_dummy)
r2_lasso   <- caret::R2(pred_lasso, y_test_dummy)

cat("\n===== LASSO =====\n")
cat("RMSE:", rmse_lasso, "\n")
cat("MAE :", mae_lasso, "\n")
cat("R2  :", r2_lasso, "\n")

# Coefficients
coef(lasso_model)

# =========================================================

# 10) MODEL 4 - RANDOM FOREST
# =========================================================

set.seed(123)

rf_model <- randomForest(
  MEDV ~ .,
  data = train_data,
  ntree = 500,
  mtry = floor(sqrt(ncol(x_train))),
  importance = TRUE
)

print(rf_model)

# Random Forest predictions
pred_rf <- predict(rf_model, newdata = test_data)

# Random Forest metrics
rmse_rf <- caret::RMSE(pred_rf, y_test)
mae_rf  <- caret::MAE(pred_rf, y_test)
r2_rf   <- caret::R2(pred_rf, y_test)

cat("===== RANDOM FOREST =====\n")
cat("RMSE:", rmse_rf, "\n")
cat("MAE :", mae_rf, "\n")
cat("R2  :", r2_rf, "\n")

# Internal RF importance
importance(rf_model)
varImpPlot(rf_model)

# =========================================================
# 11) MODEL 5 - XGBOOST
# =========================================================

y_train_xgb <- y_train_dummy
y_test_xgb  <- y_test_dummy

# Create DMatrix objects
dtrain <- xgb.DMatrix(data = x_train_matrix, label = y_train_xgb)
dtest  <- xgb.DMatrix(data = x_test_matrix, label = y_test_xgb)

# Model parameters
params <- list(
  objective = "reg:squarederror",
  eval_metric = "rmse",
  max_depth = 4,
  eta = 0.05,
  subsample = 0.8,
  colsample_bytree = 0.8
)

set.seed(123)

xgb_model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 300,
  watchlist = list(train = dtrain, test = dtest),
  verbose = 0
)

# XGBoost predictions
pred_xgb <- predict(xgb_model, newdata = dtest)

# XGBoost metrics
rmse_xgb <- caret::RMSE(pred_xgb, y_test_xgb)
mae_xgb  <- caret::MAE(pred_xgb, y_test_xgb)
r2_xgb   <- caret::R2(pred_xgb, y_test_xgb)

cat("\n===== XGBOOST =====\n")
cat("RMSE:", rmse_xgb, "\n")
cat("MAE :", mae_xgb, "\n")
cat("R2  :", r2_xgb, "\n")

# Internal XGBoost importance
imp_xgb <- xgb.importance(model = xgb_model)
print(imp_xgb)

xgb.plot.importance(imp_xgb)

# =========================================================
# 12) MODEL COMPARISON
# =========================================================

model_comparison <- data.frame(
  Model = c("Random Forest", "MLR", "PLS", "LASSO", "XGBoost"),
  RMSE = c(rmse_rf, rmse_mlr, rmse_pls, rmse_lasso, rmse_xgb),
  MAE  = c(mae_rf, mae_mlr, mae_pls, mae_lasso, mae_xgb),
  R2   = c(r2_rf, r2_mlr, r2_pls, r2_lasso, r2_xgb)
)

print(model_comparison)

comparison_long <- model_comparison %>%
  pivot_longer(cols = c(RMSE, MAE, R2), names_to = "Metric", values_to = "Value")

ggplot(comparison_long, aes(x = Model, y = Value, fill = Model)) +
  geom_col(position = "dodge") +
  facet_wrap(~Metric, scales = "free_y") +
  theme_minimal() +
  labs(
    title = "Comparison between Models",
    x = "Model",
    y = "Value"
  )

# =========================================================
# 13) ACTUAL VS PREDICTED FOR ALL MODELS
# =========================================================

results_compare <- data.frame(
  Actual = y_test,
  RandomForest = pred_rf,
  MLR = pred_mlr,
  PLS = pred_pls,
  LASSO = pred_lasso,
  XGBoost = pred_xgb
)

p_rf <- ggplot(results_compare, aes(x = Actual, y = RandomForest)) +
  geom_point(color = "steelblue", alpha = 0.7) +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed") +
  theme_minimal() +
  labs(title = "Actual vs Predicted - Random Forest")

p_mlr <- ggplot(results_compare, aes(x = Actual, y = MLR)) +
  geom_point(color = "orange", alpha = 0.7) +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed") +
  theme_minimal() +
  labs(title = "Actual vs Predicted - MLR")

p_pls <- ggplot(results_compare, aes(x = Actual, y = PLS)) +
  geom_point(color = "purple", alpha = 0.7) +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed") +
  theme_minimal() +
  labs(title = "Actual vs Predicted - PLS")

p_lasso <- ggplot(results_compare, aes(x = Actual, y = LASSO)) +
  geom_point(color = "brown", alpha = 0.7) +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed") +
  theme_minimal() +
  labs(title = "Actual vs Predicted - LASSO")

p_xgb <- ggplot(results_compare, aes(x = Actual, y = XGBoost)) +
  geom_point(color = "darkgreen", alpha = 0.7) +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed") +
  theme_minimal() +
  labs(title = "Actual vs Predicted - XGBoost")

(p_rf + p_mlr) / (p_pls + p_lasso) / p_xgb

# =========================================================
# 14) IML - PREDICTOR OBJECTS
# =========================================================

# Predictor for Random Forest
predictor_rf <- Predictor$new(
  model = rf_model,
  data = x_test,
  y = y_test
)

# Predictor for XGBoost
# Important: use the dummy-encoded dataset in iml
predictor_xgb <- Predictor$new(
  model = xgb_model,
  data = x_test_dummy,
  y = y_test_xgb,
  predict.function = function(model, newdata) {
    predict(model, newdata = as.matrix(newdata))
  }
)

# =========================================================
# 15) GLOBAL PERMUTATION IMPORTANCE - IML
# =========================================================

feat_imp_rf <- FeatureImp$new(
  predictor = predictor_rf,
  loss = "rmse"
)

feat_imp_xgb <- FeatureImp$new(
  predictor = predictor_xgb,
  loss = "rmse"
)

# Results
feat_imp_rf$results
feat_imp_xgb$results

# Plots
plot(feat_imp_rf) + ggtitle("Permutation Importance - Random Forest")
plot(feat_imp_xgb) + ggtitle("Permutation Importance - XGBoost")

# =========================================================
# 16) GLOBAL SHAP - RANDOM FOREST
# =========================================================

set.seed(123)

n_obs <- 30
sample_obs <- sample(1:nrow(x_test), n_obs)

shap_list_rf <- list()

for (i in seq_along(sample_obs)) {
  
  obs <- sample_obs[i]
  
  shap_i <- Shapley$new(
    predictor = predictor_rf,
    x.interest = x_test[obs, ],
    sample.size = 100
  )
  
  result_i <- shap_i$results %>%
    dplyr::select(feature, phi) %>%
    dplyr::mutate(obs = obs)
  
  shap_list_rf[[i]] <- result_i
}

shap_global_rf <- dplyr::bind_rows(shap_list_rf) %>%
  dplyr::group_by(feature) %>%
  dplyr::summarise(mean_abs_shap = mean(abs(phi), na.rm = TRUE), .groups = "drop") %>%
  dplyr::arrange(desc(mean_abs_shap))

print(shap_global_rf)
names(shap_global_rf)

ggplot(shap_global_rf, aes(x = reorder(feature, mean_abs_shap), y = mean_abs_shap)) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  theme_minimal() +
  labs(
    title = "Global SHAP - Random Forest",
    x = "Variable",
    y = "Mean |SHAP|"
  )

# =========================================================
# 17) GLOBAL SHAP - XGBOOST
# =========================================================

shap_list_xgb <- list()

for (i in seq_along(sample_obs)) {
  
  obs <- sample_obs[i]
  
  shap_i <- Shapley$new(
    predictor = predictor_xgb,
    x.interest = x_test_dummy[obs, , drop = FALSE],
    sample.size = 100
  )
  
  result_i <- shap_i$results %>%
    dplyr::select(feature, phi) %>%
    dplyr::mutate(obs = obs)
  
  shap_list_xgb[[i]] <- result_i
}

shap_global_xgb <- dplyr::bind_rows(shap_list_xgb) %>%
  dplyr::group_by(feature) %>%
  dplyr::summarise(mean_abs_shap = mean(abs(phi), na.rm = TRUE)) %>%
  dplyr::arrange(desc(mean_abs_shap))

print(shap_global_xgb)

ggplot(shap_global_xgb, aes(x = reorder(feature, mean_abs_shap), y = mean_abs_shap)) +
  geom_col(fill = "darkgreen") +
  coord_flip() +
  theme_minimal() +
  labs(
    title = "Global SHAP - XGBoost",
    x = "Variable",
    y = "Mean |SHAP|"
  )

# =========================================================
# 18) FEATURE EFFECT ANALYSIS - OPTIONAL
# =========================================================

effect_rf_lstat <- FeatureEffect$new(
  predictor = predictor_rf,
  feature = "LSTAT",
  method = "pdp"
)

plot(effect_rf_lstat) +
  ggtitle("PDP - LSTAT - Random Forest")

effect_xgb_lstat <- FeatureEffect$new(
  predictor = predictor_xgb,
  feature = "LSTAT",
  method = "pdp"
)

plot(effect_xgb_lstat) +
  ggtitle("PDP - LSTAT - XGBoost")

# =========================================================
# 19) AUTOMATED CONCLUSION
# =========================================================

cat("\n==============================\n")
cat("FINAL SUMMARY\n")
cat("==============================\n")

print(model_comparison)

best_model <- model_comparison %>%
  arrange(RMSE) %>%
  slice(1)

cat("\nBest model based on RMSE:", best_model$Model, "\n")
cat("RMSE:", best_model$RMSE, "| MAE:", best_model$MAE, "| R2:", best_model$R2, "\n")

cat("Interpretation was performed using the iml package for Random Forest and XGBoost.\n")
cat("Permutation importance and global SHAP were calculated for these models.\n")

