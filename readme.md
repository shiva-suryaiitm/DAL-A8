# DA5401 A8: Ensemble Learning for Complex Regression Modeling on Bike Share Data 
# PH21B009 - Shivasurya C M

This project analyzes the **UCI Bike Sharing Dataset (hour.csv)** to understand and predict hourly bike rental counts.  
The objective is to explore how different machine learning models — including single models and ensemble methods — perform on this regression task, and how **bias–variance trade-offs** influence model accuracy.

---

## Dataset
- Source: **UCI Machine Learning Repository — Bike Sharing Dataset**
- File used: `hour.csv`
- Target variable: `cnt` (total bike rentals)

---

# Part A: Data Preprocessing & Baseline Models

### **Steps**
1. Loaded dataset and dropped irrelevant columns:
   - `instant`, `dteday`, `casual`, `registered`
2. Applied **One-Hot Encoding** to categorical variables:
   - `season`, `mnth`, `hr`, `weekday`, `holiday`, `workingday`, `weathersit`
3. Train/Test split: 80/20
4. Trained two baseline models:
   - **Decision Tree Regressor (max_depth=6)**
   - **Linear Regression**

### **Baseline Results**
| Model               | RMSE      |
|---------------------|-----------|
| Decision Tree       | 118.4269  |
| Linear Regression   | **100.4459** |

**Baseline model selected:** Linear Regression (lower RMSE)

---

# Part B: Ensemble Techniques — Bagging & Boosting

### **1. Bagging Regressor**
- Base estimator: Decision Tree (max_depth=6)
- 50 estimators
- **Goal:** Reduce variance

**RMSE:** 112.3305  
Bagging reduced variance but did **not** beat Linear Regression.

---

### **2. Gradient Boosting Regressor**
- Sequential trees to reduce bias
- **Goal:** Bias reduction

**RMSE:** **78.9652**  
Boosting significantly outperformed all previous models by reducing bias.

---

# Part C: Stacking Regressor (Optimal Ensemble)

### **Base Learners (Level 0)**
- **KNN Regressor**
- **Bagging Regressor**
- **Gradient Boosting Regressor**

### **Meta Learner (Level 1)**
- **Ridge Regression**

### **Result**
**RMSE:** **67.0345**  
Stacking produced the **best performance**, effectively combining strengths of all base models.

---

# Part D: Final Comparison & Conclusion

## RMSE Summary Table

| Model                            | RMSE      |
|----------------------------------|-----------|
| **Baseline (Linear Regression)** | 100.4459  |
| Decision Tree                    | 118.4269  |
| Bagging Regressor                | 112.3305  |
| Gradient Boosting Regressor      | 78.9652   |
| **Stacking Regressor**           | **67.0345** |

---

## Conclusion

- The **Stacking Regressor** is the best-performing model with **RMSE = 67.03**.
- It outperforms single models and other ensembles because:
  - **Bias–variance trade-off optimization**:
    - Bagging minimizes variance
    - Boosting minimizes bias
    - KNN captures local structure
  - **Model diversity**:
    - Each base learner captures different error patterns
    - Ridge meta-learner combines them optimally
- Stacking achieves a superior balance of **low bias + low variance**, leading to the most accurate generalization performance.

---

# Visualizations

The following plots were generated:

- **Predicted vs Actual Plots** (DT, Bagging, GBM, Stacking)
- **Residual Plots**
- **Colorful RMSE Comparison Charts**
- **RMSE Trend Line**

These visualizations clearly show:
- Bagging smooths predictions (variance reduction)
- Boosting aligns closely with the true values (bias reduction)
- Stacking gives the tightest scatter and smallest residuals

---