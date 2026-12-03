#!/usr/bin/env python
# coding: utf-8

# In[6]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# In[8]:


df = pd.read_csv(r"D:\Data Analyst\Project\Employee_Attrition_Analysis\Employee-Attrition.csv")

print("Dataset loaded successfully!")


# In[9]:


print(df.shape)
df.head()


# In[10]:


df.head()


# In[11]:


df.tail()


# In[12]:


print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])


# In[13]:


df.info()


# In[14]:


# Statistical summary
df.describe()


# In[15]:


# Check categorical columns
df.describe(include='object')


# In[16]:


# Display column names
print(df.columns.tolist())


# In[17]:


# Step 3 – Data Quality Analysis
# 3.1 Missing values

df.isnull().sum()


# In[18]:


# 3.2. Total missing values

print("Total Missing Values:", df.isnull().sum().sum())


# In[19]:


# 3.3 Duplicate records
print("Duplicate Rows:", df.duplicated().sum())


# In[20]:


# 3.4 Unique values
df.nunique()


# In[21]:


# 3.5 Check target variable
df['Attrition'].value_counts()


# In[22]:


# 3.6 Attrition column
df['Attrition'].describe()


# In[23]:


# Step 4 – Data Cleaning
# 4.1 Check missing values
df.isnull().sum()


# In[24]:


# 4.2 Check total missing values
print("Total Missing Values:", df.isnull().sum().sum())


# In[25]:


# 4.3 Check duplicate records
print("Duplicate Rows:", df.duplicated().sum())


# In[26]:


# 4.4 Check duplicate Employee IDs
print("Duplicate Employee IDs:", df['EmployeeNumber'].duplicated().sum())


# In[27]:


# 4.5 Check unique values in categorical columns
for col in df.select_dtypes(include='object').columns:
    print("\n", col)
    print(df[col].unique())


# In[28]:


# 4.6 Check unnecessary columns
df.columns


# In[29]:


# 4.7 Remove Unnecessary columns
df.drop(
    ['EmployeeCount', 'Over18', 'StandardHours'],
    axis=1,
    inplace=True
)


# In[30]:


# 4.8 Verify cleaned dataset
print("Rows and Columns:", df.shape)
print(df.head())


# In[31]:


# Step 5 – Exploratory Data Analysis (EDA)
# 5.1 Overall employee count
total_employees = df.shape[0]

print("Total Employees:", total_employees)


# In[32]:


# 5.2 Count employees based on attrition
attrition_count = df['Attrition'].value_counts()

print(attrition_count)


# In[33]:


# 5.3 Calculate attrition percentage
attrition_percentage = df['Attrition'].value_counts(normalize=True) * 100

print(attrition_percentage)


# In[34]:


# 5.4 Calculate overall attrition rate
total_employees = len(df)

employees_left = (df['Attrition'] == 'Yes').sum()

attrition_rate = (employees_left / total_employees) * 100

print("Total Employees:", total_employees)
print("Employees Left:", employees_left)
print("Attrition Rate:", round(attrition_rate, 2), "%")


# In[35]:


# 5.5 Visualize overall attrition
plt.figure(figsize=(6,6))

df['Attrition'].value_counts().plot(
    kind='pie',
    autopct='%1.1f%%',
    startangle=90
)

plt.title("Employee Attrition Distribution")
plt.ylabel("")

plt.show()


# In[36]:


# 5.6 Department-wise employee attrition
department_attrition = df.groupby(
    'Department'
)['Attrition'].value_counts().unstack()

print(department_attrition)


# In[37]:


# To calculate department-wise attrition percentage:
department_rate = df.groupby('Department').apply(
    lambda x: (x['Attrition'] == 'Yes').mean() * 100,
    include_groups=False
)

print(department_rate.round(2))


# In[38]:


# Visualize the results:
department_rate.plot(
    kind='bar',
    figsize=(8,5)
)

plt.title("Department-wise Attrition Rate")
plt.xlabel("Department")
plt.ylabel("Attrition Rate (%)")
plt.xticks(rotation=0)
plt.show()


# In[ ]:


#Step 6 – Employee Attrition Analysis(Advanced Exploratory Data Analysis (EDA).)

#6.1 Age-wise attrition analysis


# In[ ]:


# Business question: Which age group has the highest employee attrition?


# In[39]:


# First, create age groups.
df['Age_Group'] = pd.cut(
    df['Age'],
    bins=[18, 25, 35, 45, 55, 65],
    labels=['18-25', '26-35', '36-45', '46-55', '56-65'],
    include_lowest=True
)


# In[40]:


# Calculate attrition by age group.
age_attrition = df.groupby(
    'Age_Group',
    observed=False
)['Attrition'].value_counts().unstack()

print(age_attrition)


# In[41]:


# Calculate attrition percentage.
age_rate = df.groupby(
    'Age_Group',
    observed=False
).apply(
    lambda x: (x['Attrition'] == 'Yes').mean() * 100,
    include_groups=False
)

print(age_rate.round(2))


# In[42]:


# Visualization:
age_rate.plot(kind='bar', figsize=(8,5))

plt.title("Age-wise Employee Attrition Rate")
plt.xlabel("Age Group")
plt.ylabel("Attrition Rate (%)")
plt.xticks(rotation=0)
plt.show()


# In[43]:


#6.2 Gender-wise attrition analysis
#Business question: Does attrition differ by gender?
gender_attrition = df.groupby('Gender').apply(
    lambda x: (x['Attrition'] == 'Yes').mean() * 100,
    include_groups=False
)

print(gender_attrition.round(2))


# In[44]:


# Visualization:
gender_attrition.plot(kind='bar', figsize=(6,4))

plt.title("Gender-wise Attrition Rate")
plt.xlabel("Gender")
plt.ylabel("Attrition Rate (%)")
plt.xticks(rotation=0)
plt.show()


# In[ ]:


#6.3 Salary-wise attrition analysis
#Business question: Are employees with lower salaries more likely to leave?


# In[45]:


salary_attrition = df.groupby('Attrition')['MonthlyIncome'].mean()

print(salary_attrition)


# In[46]:


# Visualization:
sns.boxplot(
    x='Attrition',
    y='MonthlyIncome',
    data=df
)

plt.title("Monthly Income vs Employee Attrition")
plt.show()


# In[47]:


#6.4 Job satisfaction vs attrition
#Business question: Does job satisfaction have an association with employee attrition?
satisfaction = df.groupby('JobSatisfaction').apply(
    lambda x: (x['Attrition'] == 'Yes').mean() * 100,
    include_groups=False
)

print(satisfaction.round(2))


# In[48]:


# Visualization:
satisfaction.plot(kind='bar', figsize=(7,4))

plt.title("Job Satisfaction vs Attrition")
plt.xlabel("Job Satisfaction Level")
plt.ylabel("Attrition Rate (%)")
plt.xticks(rotation=0)
plt.show()


# In[49]:


# 6.5 Overtime vs attrition
#Business question: Are employees working overtime more likely to leave?

overtime_attrition = df.groupby('OverTime').apply(
    lambda x: (x['Attrition'] == 'Yes').mean() * 100,
    include_groups=False
)

print(overtime_attrition.round(2))


# In[50]:


# Visualization:
overtime_attrition.plot(kind='bar', figsize=(6,4))

plt.title("Overtime vs Employee Attrition")
plt.xlabel("Overtime")
plt.ylabel("Attrition Rate (%)")
plt.xticks(rotation=0)
plt.show()


# In[53]:


# 6.6 Years at company vs attrition
# Business question: Does employee experience influence attrition?

experience_attrition = df.groupby('YearsAtCompany').apply(
    lambda x: (x['Attrition'] == 'Yes').mean() * 100,
    include_groups=False
)

print(experience_attrition)


# In[54]:


# Visualization:
experience_attrition.plot(figsize=(10,5))

plt.title("Years at Company vs Attrition")
plt.xlabel("Years at Company")
plt.ylabel("Attrition Rate (%)")
plt.show()


# In[56]:


# Step 7 – Advanced Data Visualization using Python


# In[57]:


# 7.1 Department-wise Attrition Count
# Business question: Which department has the highest number of employees leaving?

plt.figure(figsize=(8,5))

sns.countplot(
    data=df,
    x='Department',
    hue='Attrition'
)

plt.title("Department-wise Employee Attrition")
plt.xlabel("Department")
plt.ylabel("Number of Employees")
plt.xticks(rotation=15)
plt.legend(title="Attrition")

plt.show()


# In[58]:


# 7.2 Job Role-wise Attrition
# Business question: Which job roles experience higher employee turnover?
plt.figure(figsize=(12,6))

sns.countplot(
    data=df,
    y='JobRole',
    hue='Attrition'
)

plt.title("Job Role-wise Employee Attrition")
plt.xlabel("Number of Employees")
plt.ylabel("Job Role")
plt.legend(title="Attrition")

plt.show()


# In[59]:


# 7.3 Marital Status vs Attrition
# Business question: How does attrition differ across marital status groups?
plt.figure(figsize=(7,5))

sns.countplot(
    data=df,
    x='MaritalStatus',
    hue='Attrition'
)

plt.title("Marital Status vs Employee Attrition")
plt.xlabel("Marital Status")
plt.ylabel("Employee Count")

plt.show()


# In[60]:


# 7.4 Business Travel vs Attrition
# Business question: Are employees who travel frequently more likely to leave?
plt.figure(figsize=(8,5))

sns.countplot(
    data=df,
    x='BusinessTravel',
    hue='Attrition'
)

plt.title("Business Travel vs Employee Attrition")
plt.xlabel("Business Travel")
plt.ylabel("Employee Count")
plt.xticks(rotation=15)

plt.show()


# In[ ]:


# 7.5 Correlation Heatmap
# Business question: Which numerical factors have a relationship with employee attrition?


# In[64]:


# First, convert Attrition into numerical values.
df['Attrition_Encoded'] = df['Attrition'].map({
    'Yes': 1,
    'No': 0
})


# In[65]:


# Create correlation matrix.
corr = df.select_dtypes(include='number').drop(
    columns=['EmployeeNumber'],
    errors='ignore'
).corr()


# In[66]:


# Vizualization:
plt.figure(figsize=(14,10))

sns.heatmap(
    corr,
    cmap='coolwarm',
    annot=False,
    linewidths=0.5
)

plt.title("Employee Attrition Correlation Heatmap")
plt.show()


# In[67]:


# 7.6 Attrition rate by Job Role
# Let's create a more useful chart using percentages instead of counts.
job_role_rate = df.groupby('JobRole').apply(
    lambda x: (x['Attrition'] == 'Yes').mean() * 100,
    include_groups=False
).sort_values(ascending=False)

print(job_role_rate.round(2))


# In[68]:


# Visualization:
plt.figure(figsize=(10,6))

sns.barplot(
    x=job_role_rate.values,
    y=job_role_rate.index
)

plt.title("Job Role-wise Attrition Rate")
plt.xlabel("Attrition Rate (%)")
plt.ylabel("Job Role")

plt.show()


# In[73]:


# 7.7 Save all charts
plt.figure(figsize=(8,5))

sns.countplot(
    data=df,
    x='Department',
    hue='Attrition'
)

plt.title("Department-wise Attrition")

plt.savefig(
    "Output_Charts/department_attrition.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# In[71]:


# 8.1 Create an HR summary


# In[74]:


total_employees = len(df)

employees_left = (df['Attrition'] == 'Yes').sum()

employees_stayed = (df['Attrition'] == 'No').sum()

attrition_rate = (employees_left / total_employees) * 100

retention_rate = (employees_stayed / total_employees) * 100

print("===== HR ANALYTICS SUMMARY =====")

print("Total Employees:", total_employees)

print("Employees Left:", employees_left)

print("Employees Stayed:", employees_stayed)

print("Attrition Rate:", round(attrition_rate, 2), "%")

print("Retention Rate:", round(retention_rate, 2), "%")


# In[75]:


# 8.2 Identify the department with the highest attrition rate

department_rate = df.groupby('Department').apply(
    lambda x: (x['Attrition'] == 'Yes').mean() * 100,
    include_groups=False
)

highest_department = department_rate.idxmax()

highest_rate = department_rate.max()

print("Department with Highest Attrition:", highest_department)

print("Attrition Rate:", round(highest_rate, 2), "%")


# In[76]:


# 8.3 Identify the job role with the highest attrition rate
job_role_rate = df.groupby('JobRole').apply(
    lambda x: (x['Attrition'] == 'Yes').mean() * 100,
    include_groups=False
)

print(job_role_rate.sort_values(ascending=False))

print("Highest Attrition Job Role:", job_role_rate.idxmax())


# In[77]:


# 8.4 Analyze overtime impact
overtime_rate = df.groupby('OverTime').apply(
    lambda x: (x['Attrition'] == 'Yes').mean() * 100,
    include_groups=False
)

print(overtime_rate.round(2))


# In[78]:


# Identify the group with the highest attrition rate:

print("Highest Attrition Overtime Group:", overtime_rate.idxmax())


# In[79]:


# 8.5 Compare average salaries
salary_comparison = df.groupby('Attrition')['MonthlyIncome'].mean()

print(salary_comparison)


# In[80]:


pip install streamlit pandas numpy plotly


# In[38]:


get_ipython().run_cell_magic('writefile', '"D:/Data Analyst/Project/Employee_Attrition_Analysis/dashboard.py"', '\n\nimport streamlit as st\nimport pandas as pd\nimport plotly.express as px\n\n# ==================================================\n# 1. PAGE CONFIGURATION\n# ==================================================\n\nst.set_page_config(\n    page_title="Employee Attrition Dashboard",\n    page_icon="📊",\n    layout="wide"\n)\n\n# ==================================================\n# 2. CUSTOM CSS\n# ==================================================\n\nst.markdown("""\n<style>\n\n.main {\n    background-color: #FFFFFF;\n}\n\nh1 {\n    color: #243B53;\n    font-weight: bold;\n}\n\nh2, h3 {\n    color: #334E68;\n}\n\n[data-testid="stMetric"] {\n    background-color: #F0F4F8;\n    padding: 18px;\n    border-radius: 12px;\n    border: 1px solid #B8CDE3;\n}\n\n[data-testid="stMetricLabel"] {\n    color: #486581;\n}\n\n[data-testid="stMetricValue"] {\n    color: #102A43;\n}\n\n</style>\n""", unsafe_allow_html=True)\n\n\n# ==================================================\n# 3. LOAD DATASET\n# ==================================================\n\n@st.cache_data\ndef load_data():\n\n    file_path = (\n        r"D:\\Data Analyst\\Project\\Employee_Attrition_Analysis"\n        r"\\Employee-Attrition.csv"\n    )\n\n    df = pd.read_csv(file_path)\n\n    df.columns = df.columns.str.strip()\n\n    df["Attrition"] = df["Attrition"].astype(str).str.strip()\n\n    df["Attrition_Flag"] = (\n        df["Attrition"].str.lower().map({\n            "yes": 1,\n            "no": 0\n        })\n    )\n\n    df = df.dropna(subset=["Attrition_Flag"]).copy()\n\n    df["Attrition_Flag"] = df["Attrition_Flag"].astype(int)\n\n    df["Age_Group"] = pd.cut(\n        df["Age"],\n        bins=[0, 25, 35, 45, 55, 100],\n        labels=["18-25", "26-35", "36-45", "46-55", "56+"]\n    )\n\n    return df\n\n\ntry:\n    df = load_data()\n\nexcept Exception as e:\n    st.error(f"Dataset loading error: {e}")\n    st.stop()\n\n\n# ==================================================\n# 4. DASHBOARD HEADER\n# ==================================================\n\nst.title("📊 Employee Attrition Analysis Dashboard")\n\nst.markdown(\n    "##### HR Analytics | Employee Retention | Workforce Insights"\n)\n\nst.markdown("---")\n\n\n# ==================================================\n# 5. SIDEBAR FILTERS\n# ==================================================\n\nst.sidebar.title("🔍 Dashboard Filters")\n\ndepartment_options = (\n    ["All"] +\n    sorted(df["Department"].dropna().unique().tolist())\n)\n\ngender_options = (\n    ["All"] +\n    sorted(df["Gender"].dropna().unique().tolist())\n)\n\njobrole_options = (\n    ["All"] +\n    sorted(df["JobRole"].dropna().unique().tolist())\n)\n\nselected_department = st.sidebar.selectbox(\n    "Department",\n    department_options\n)\n\nselected_gender = st.sidebar.selectbox(\n    "Gender",\n    gender_options\n)\n\nselected_jobrole = st.sidebar.selectbox(\n    "Job Role",\n    jobrole_options\n)\n\n\n# ==================================================\n# 6. APPLY FILTERS\n# ==================================================\n\nfiltered_df = df.copy()\n\nif selected_department != "All":\n    filtered_df = filtered_df[\n        filtered_df["Department"] == selected_department\n    ]\n\nif selected_gender != "All":\n    filtered_df = filtered_df[\n        filtered_df["Gender"] == selected_gender\n    ]\n\nif selected_jobrole != "All":\n    filtered_df = filtered_df[\n        filtered_df["JobRole"] == selected_jobrole\n    ]\n\n\n# ==================================================\n# 7. KPI CARDS\n# ==================================================\n\nst.header("Key Performance Indicators")\n\ntotal_employees = len(filtered_df)\n\nemployees_left = filtered_df["Attrition_Flag"].sum()\n\nattrition_rate = (\n    employees_left / total_employees * 100\n    if total_employees > 0 else 0\n)\n\naverage_salary = (\n    filtered_df["MonthlyIncome"].mean()\n    if total_employees > 0 else 0\n)\n\nk1, k2, k3, k4 = st.columns(4)\n\nk1.metric("Total Employees", f"{total_employees:,}")\n\nk2.metric("Employees Left", f"{employees_left:,}")\n\nk3.metric("Attrition Rate", f"{attrition_rate:.2f}%")\n\nk4.metric("Average Monthly Salary", f"₹{average_salary:,.0f}")\n\n\nst.markdown("---")\n\n\n# ==================================================\n# 8. COMMON CHART DESIGN\n# ==================================================\n\nCHART_BG = "#E8F1FF"\nBORDER_COLOR = "#8BAEDB"\nTEXT_COLOR = "#243B53"\n\n\ndef style_chart(fig):\n\n    fig.update_layout(\n        height=380,\n\n        # Background\n        paper_bgcolor="#E8F1FF",\n        plot_bgcolor="#E8F1FF",\n\n        # All general text\n        font=dict(\n            color="black",\n            size=13\n        ),\n\n        # Chart title\n        title=dict(\n            font=dict(\n                color="black",\n                size=18\n            )\n        ),\n\n        # X-axis\n        xaxis=dict(\n            title_font=dict(color="black", size=14),\n            tickfont=dict(color="black", size=12),\n            showgrid=False,\n            zeroline=False\n        ),\n\n        # Y-axis\n        yaxis=dict(\n            title_font=dict(color="black", size=14),\n            tickfont=dict(color="black", size=12),\n            showgrid=True,\n            gridcolor="#CFDDF0",\n            zeroline=False\n        ),\n\n        # Legend\n        legend=dict(\n            font=dict(color="black", size=12)\n        ),\n\n        # Margins\n        margin=dict(\n            l=35,\n            r=25,\n            t=65,\n            b=45\n        )\n    )\n\n    # Data labels\n    fig.update_traces(\n        textfont=dict(\n            color="black",\n            size=12\n        )\n    )\n\n    return fig\n\n\ndef show_chart(title, fig):\n\n    # Streamlit card with matching border\n    with st.container(border=True):\n\n        st.subheader(title)\n\n        fig = style_chart(fig)\n\n        st.plotly_chart(\n            fig,\n            use_container_width=True,\n            config={"displayModeBar": False}\n        )\n\n\n# ==================================================\n# 9. CHART 1 & 2\n# ==================================================\n\ncol1, col2 = st.columns(2)\n\nwith col1:\n\n    dept_data = (\n        filtered_df.groupby("Department")\n        .agg(\n            Employees_Left=("Attrition_Flag", "sum")\n        )\n        .reset_index()\n    )\n\n    fig1 = px.bar(\n        dept_data,\n        x="Department",\n        y="Employees_Left",\n        color="Department",\n        text="Employees_Left",\n        title="Employees Left by Department",\n        template="plotly_white"\n    )\n\n    fig1.update_layout(showlegend=False)\n\n    show_chart(\n        "1. Department-wise Attrition",\n        fig1\n    )\n\n\nwith col2:\n\n    age_data = (\n        filtered_df.groupby("Age_Group", observed=True)\n        .agg(\n            Total_Employees=("Attrition_Flag", "count"),\n            Employees_Left=("Attrition_Flag", "sum")\n        )\n        .reset_index()\n    )\n\n    age_data = age_data[\n        age_data["Total_Employees"] > 0\n    ].copy()\n\n    age_data["Attrition_Rate"] = (\n        age_data["Employees_Left"] /\n        age_data["Total_Employees"] * 100\n    )\n\n    fig2 = px.bar(\n        age_data,\n        x="Age_Group",\n        y="Attrition_Rate",\n        color="Age_Group",\n        text=age_data["Attrition_Rate"].round(2),\n        title="Attrition Rate by Age Group",\n        template="plotly_white"\n    )\n\n    fig2.update_layout(\n        showlegend=False,\n        yaxis_title="Attrition Rate (%)"\n    )\n\n    show_chart(\n        "2. Age Group-wise Attrition",\n        fig2\n    )\n\n\nst.markdown("---")\n\n\n# ==================================================\n# 10. CHART 3 & 4\n# ==================================================\n\ncol3, col4 = st.columns(2)\n\nwith col3:\n\n    gender_data = (\n        filtered_df.groupby("Gender")\n        .agg(\n            Employees_Left=("Attrition_Flag", "sum")\n        )\n        .reset_index()\n    )\n\n    gender_data = gender_data[\n        gender_data["Employees_Left"] > 0\n    ]\n\n    fig3 = px.pie(\n        gender_data,\n        names="Gender",\n        values="Employees_Left",\n        hole=0.45,\n        title="Employees Left by Gender",\n        template="plotly_white"\n    )\n\n    show_chart(\n        "3. Gender-wise Attrition",\n        fig3\n    )\n\n\nwith col4:\n\n    jobrole_data = (\n        filtered_df.groupby("JobRole")\n        .agg(\n            Employees_Left=("Attrition_Flag", "sum")\n        )\n        .reset_index()\n        .sort_values("Employees_Left", ascending=True)\n    )\n\n    fig4 = px.bar(\n        jobrole_data,\n        x="Employees_Left",\n        y="JobRole",\n        orientation="h",\n        color="Employees_Left",\n        text="Employees_Left",\n        title="Employees Left by Job Role",\n        template="plotly_white"\n    )\n\n    show_chart(\n        "4. Job Role-wise Attrition",\n        fig4\n    )\n\n\nst.markdown("---")\n\n\n# ==================================================\n# 11. CHART 5 & 6\n# ==================================================\n\ncol5, col6 = st.columns(2)\n\nwith col5:\n\n    overtime_data = (\n        filtered_df.groupby("OverTime")\n        .agg(\n            Employees_Left=("Attrition_Flag", "sum")\n        )\n        .reset_index()\n    )\n\n    fig5 = px.bar(\n        overtime_data,\n        x="OverTime",\n        y="Employees_Left",\n        color="OverTime",\n        text="Employees_Left",\n        title="Employees Left by Overtime",\n        template="plotly_white"\n    )\n\n    fig5.update_layout(showlegend=False)\n\n    show_chart(\n        "5. Overtime-wise Attrition",\n        fig5\n    )\n\n\nwith col6:\n\n    salary_data = (\n        filtered_df.groupby("Department")\n        .agg(\n            Average_Salary=("MonthlyIncome", "mean")\n        )\n        .reset_index()\n    )\n\n    fig6 = px.bar(\n        salary_data,\n        x="Department",\n        y="Average_Salary",\n        color="Department",\n        text="Average_Salary",\n        title="Average Monthly Salary by Department",\n        template="plotly_white"\n    )\n\n    fig6.update_layout(\n        showlegend=False,\n        yaxis_title="Average Monthly Salary (₹)"\n    )\n\n    show_chart(\n        "6. Monthly Salary Analysis",\n        fig6\n    )\n\n\n# ==================================================\n# 12. EMPLOYEE DETAILS\n# ==================================================\n\nst.markdown("---")\n\nst.header("Employee Attrition Details")\n\nshow_data = st.checkbox("Show Employee Data")\n\nif show_data:\n\n    st.dataframe(\n        filtered_df,\n        use_container_width=True\n    )\n\n\n# ==================================================\n# 13. FOOTER\n# ==================================================\n\nst.markdown("---")\n\nst.markdown(\n    """\n    <center>\n        <p style="color:gray;">\n        Employee Attrition Analysis Dashboard |\n        Python | Pandas | Plotly | Streamlit\n        </p>\n    </center>\n    """,\n    unsafe_allow_html=True\n)\n')


# In[39]:


import os

file_path = r"D:\Data Analyst\Project\Employee_Attrition_Analysis\dashboard.py"

print("Dashboard file exists:", os.path.exists(file_path))


# In[ ]:





# In[ ]:





# In[ ]:





# In[32]:


with open(file_path, "r") as f:
    for i, line in enumerate(f, 1):
        if "BASE_DIR" in line or "DATA_PATH" in line or "read_csv" in line:
            print(i, line.strip())


# In[33]:


with open(file_path, "r") as f:
    print(f.read()[:500])


# In[42]:


import os

project_path = r"D:\Data Analyst\Project\Employee_Attrition_Analysis"

config_folder = os.path.join(project_path, ".streamlit")

os.makedirs(config_folder, exist_ok=True)

config_content = """
[theme]
base = "light"
primaryColor = "#2563EB"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F1F5F9"
textColor = "#1E293B"
font = "sans serif"
"""

config_path = os.path.join(config_folder, "config.toml")

with open(config_path, "w") as f:
    f.write(config_content)

print("Light theme configuration created successfully!")


# In[ ]:


## Run in cmd

## "C:\Users\USER14\anaconda3\python.exe" -m streamlit run "D:\Data Analyst\Project\Employee_Attrition_Analysis\dashboard.py"

