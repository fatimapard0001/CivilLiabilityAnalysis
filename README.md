# Civil Liability Claim Analysis

This project analyzes civil liability claim data of Rhode Island dating back from 1993 to 2001. The source code dwells into the the average claims per unit of exposure, moreover the average claims for each town and each year. This project will also include data analysis through model selection, estimation and goodness-of-fit. 
The analysis uses Python for statistical computations and Google's Gemini API for generating natural-language reports.

## 📊 Features
- Descriptive statistics of claims across years and towns
- Outlier detection and removal
- Fitting Gamma, Lognormal, and Weibull distributions
- Estimation of parameters via MLE and MoM
- Goodness-of-fit evaluation (KS test, AD statistic, AIC)
- Visualization: histograms, QQ-plots, CDF overlays
- Automated report generation using Google Gemini

## 🛠 Tech Stack
- Python 3.12
- Libraries: `numpy`, `pandas`, `scipy`, `matplotlib`, `statsmodels`
- LLM Integration: `google-generativeai`

## 📂 Project Structure
Civil_liability/
├── data/ # input data files
├── plots/ # saved plots (histogram, QQ, CDF, etc.)
├── stats_no_outliers.py # main analysis script
├── distribution_report.txt # generated LLM summary
├── venv/ # virtual environment (ignored by git)
├── README.md # project documentation
└── .gitignore # files to ignore in git

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/CivilLiabilityAnalysis.git
   cd civil-liability-analysis

2. Set up virtual environment:
   python3.12 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt

3. Change the relative path when asked in code on your end

3. Set up Gemini API key:
   export GEMINI_API_KEY="your_api_key_here"

4. Run the analysis:
   python stats_no_outliers.py

