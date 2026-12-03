# Employee Attrition Analysis

## Business Problem
Employee attrition is costly for any organisation. This project analyses
HR data to find who is leaving, why, and what HR can do to retain them.

## Dataset
Employee-Attrition.csv ([rows] employees, [columns] features)

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, Plotly, Streamlit

## What I Did
- Data quality checks: missing values, duplicates, unique values
- Data cleaning: removed unnecessary columns (EmployeeCount, Over18, StandardHours)
- Calculated overall attrition rate
- Analysed attrition by department, job role, age group, salary,
  job satisfaction, overtime, years at company, marital status, business travel
- Built a correlation heatmap for numerical factors
- Created an interactive Streamlit dashboard with KPIs and filters

## Key Findings
- Overall attrition rate: [X]%
- Highest attrition department: [name]
- Highest attrition job role: [name]
- Overtime employees leave [more/less] than others: [X]% vs [Y]%
- Employees who left earn [lower/higher] average monthly income

## Recommendations
- [e.g., Review overtime policy for high-risk roles]
- [e.g., Focus retention programs on the highest-attrition group]

## How to Run
pip install pandas plotly streamlit
streamlit run dashboard.py
