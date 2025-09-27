# Heart Disease Prediction - Machine Learning Project

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Analysis
```bash
jupyter notebook heart_disease_ml_project.ipynb
```

## Project Structure

```
.
├── heart_disease_ml_project.ipynb    # Complete ML analysis notebook
├── ML_Project_Documentation.md       # Detailed project documentation
├── requirements.txt                   # Python dependencies
├── README.md                         # This file
└── [Generated during execution]
    ├── model_comparison_results.csv  # Model performance metrics
    └── feature_importance.csv        # Feature importance rankings
```

## Project Components

### Part 1: Data Preprocessing
- Missing value imputation
- Outlier detection and treatment
- Data type conversion
- Categorical encoding

### Part 2: Exploratory Data Analysis
- Descriptive statistics
- Data visualization (histograms, box plots, scatter plots)
- Correlation analysis
- Class balance assessment

### Part 3: Machine Learning Models
- Support Vector Machine (SVM)
- Decision Tree
- Random Forest
- Ridge Regression
- K-Nearest Neighbors (KNN)
- Polynomial Regression
- Lasso Regression

## Key Features

- **Comprehensive Analysis**: Complete end-to-end ML pipeline
- **Multiple Models**: 7 different algorithms compared
- **Detailed Visualization**: Extensive plots and charts
- **Performance Metrics**: RMSE, MAE, R² Score, Cross-validation
- **Documentation**: Full technical documentation included

## Dataset

The project uses the CDC BRFSS Heart Disease dataset, which is automatically downloaded when running the notebook. The dataset contains various health indicators and demographic information used to predict heart disease occurrence.

## Results Summary

- **Best Model**: Random Forest
- **Key Metrics**: All models evaluated using RMSE, MAE, R² Score
- **Feature Importance**: Top predictive features identified
- **Visualizations**: Comprehensive comparison charts included

## How to Use

1. **Setup Environment**: Install all requirements using pip
2. **Open Notebook**: Launch Jupyter and open the .ipynb file
3. **Run Sequentially**: Execute cells in order
4. **Review Results**: Check generated CSV files and visualizations
5. **Read Documentation**: Refer to ML_Project_Documentation.md for details

## Requirements

- Python 3.8 or higher
- 4GB RAM minimum
- Internet connection (for dataset download)

## Output Files

After running the notebook, you'll find:
- `model_comparison_results.csv`: Performance metrics for all models
- `feature_importance.csv`: Feature rankings from Random Forest

## Notes

- The notebook is self-contained and downloads the dataset automatically
- All random seeds are fixed for reproducibility
- Visualizations are embedded in the notebook
- Cross-validation ensures robust performance estimates

## Author

Machine Learning Project Implementation

## License

Educational purposes - Free to use and modify