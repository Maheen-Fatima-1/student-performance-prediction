# Student Performance Prediction

This project predicts student scores (S-I, S-II, Final) based on assignment and quiz scores using linear regression models. It includes a Streamlit web app for interactive predictions and provides exploratory data analysis, visualizations, and model performance results.

## Features

-> Load and explore preprocessed student datasets  
-> Visualize distributions of scores, correlations, and boxplots  
-> Compare different regression models: Linear Regression, Multiple Regression, and Dummy Regressor  
-> Predict scores interactively for a student by entering assignment and quiz marks  
-> Display predicted S-I, S-II, and Final scores in the app  
-> Compare model performance with graphs  

## Folder Structure

```

student-performance-prediction/
│
├─ streamlit_app.py                  # Main Streamlit application
├─ combined_processed_dataset.xlsx   # Preprocessed dataset used in the app
├─ final_processed_dataset.xlsx      # Final processed marks
├─ marks_dataset.xlsx                # Original marks dataset
├─ processed_marks_final.xlsx        # processed sheets
├─ StudentPerformanceAnalysis/       # Jupyter notebooks and analysis scripts
├─ outputs/                          # Screenshots of Streamlit app outputs
├─ README.md
├─ requirements.txt

````

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/Maheen-Fatima-1/student-performance-prediction.git
cd student-performance-prediction
````

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit app:

```bash
streamlit run streamlit_app.py
```

4. Open the link provided in the terminal to interact with the app.

## Screenshots

![Boxplot](outputs/box.png)
![Decision Tree / Model Comparison](outputs/dt.png)
![Heatmap of Correlations](outputs/heatmap.png)
![MAE Comparison](outputs/mae.png)
![Prediction Input](outputs/predict.png)
![Prediction Results](outputs/predictResult.png)
![R2 Comparison](outputs/r2.png)
![Results Table](outputs/resultTable.png)
![RMSE Comparison](outputs/rmse.png)

## Dependencies

The app uses Python 3 and the following key packages:

* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn
* streamlit

## Author

Maheen Fatima

