

import streamlit as st
import pandas as pd
import plotly.express as px

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Employee Attrition Dashboard",
    page_icon="📊",
    layout="wide"
)

# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.main {
    background-color: #FFFFFF;
}

h1 {
    color: #243B53;
    font-weight: bold;
}

h2, h3 {
    color: #334E68;
}

[data-testid="stMetric"] {
    background-color: #F0F4F8;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #B8CDE3;
}

[data-testid="stMetricLabel"] {
    color: #486581;
}

[data-testid="stMetricValue"] {
    color: #102A43;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD DATASET
# ==================================================

@st.cache_data
def load_data():

    file_path = (
        r"D:\Data Analyst\Project\Employee_Attrition_Analysis"
        r"\Employee-Attrition.csv"
    )

    df = pd.read_csv(file_path)

    df.columns = df.columns.str.strip()

    df["Attrition"] = df["Attrition"].astype(str).str.strip()

    df["Attrition_Flag"] = (
        df["Attrition"].str.lower().map({
            "yes": 1,
            "no": 0
        })
    )

    df = df.dropna(subset=["Attrition_Flag"]).copy()

    df["Attrition_Flag"] = df["Attrition_Flag"].astype(int)

    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=[0, 25, 35, 45, 55, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56+"]
    )

    return df


try:
    df = load_data()

except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()


# ==================================================
# 4. DASHBOARD HEADER
# ==================================================

st.title("📊 Employee Attrition Analysis Dashboard")

st.markdown(
    "##### HR Analytics | Employee Retention | Workforce Insights"
)

st.markdown("---")


# ==================================================
# 5. SIDEBAR FILTERS
# ==================================================

st.sidebar.title("🔍 Dashboard Filters")

department_options = (
    ["All"] +
    sorted(df["Department"].dropna().unique().tolist())
)

gender_options = (
    ["All"] +
    sorted(df["Gender"].dropna().unique().tolist())
)

jobrole_options = (
    ["All"] +
    sorted(df["JobRole"].dropna().unique().tolist())
)

selected_department = st.sidebar.selectbox(
    "Department",
    department_options
)

selected_gender = st.sidebar.selectbox(
    "Gender",
    gender_options
)

selected_jobrole = st.sidebar.selectbox(
    "Job Role",
    jobrole_options
)


# ==================================================
# 6. APPLY FILTERS
# ==================================================

filtered_df = df.copy()

if selected_department != "All":
    filtered_df = filtered_df[
        filtered_df["Department"] == selected_department
    ]

if selected_gender != "All":
    filtered_df = filtered_df[
        filtered_df["Gender"] == selected_gender
    ]

if selected_jobrole != "All":
    filtered_df = filtered_df[
        filtered_df["JobRole"] == selected_jobrole
    ]


# ==================================================
# 7. KPI CARDS
# ==================================================

st.header("Key Performance Indicators")

total_employees = len(filtered_df)

employees_left = filtered_df["Attrition_Flag"].sum()

attrition_rate = (
    employees_left / total_employees * 100
    if total_employees > 0 else 0
)

average_salary = (
    filtered_df["MonthlyIncome"].mean()
    if total_employees > 0 else 0
)

k1, k2, k3, k4 = st.columns(4)

k1.metric("Total Employees", f"{total_employees:,}")

k2.metric("Employees Left", f"{employees_left:,}")

k3.metric("Attrition Rate", f"{attrition_rate:.2f}%")

k4.metric("Average Monthly Salary", f"₹{average_salary:,.0f}")


st.markdown("---")


# ==================================================
# 8. COMMON CHART DESIGN
# ==================================================

CHART_BG = "#E8F1FF"
BORDER_COLOR = "#8BAEDB"
TEXT_COLOR = "#243B53"


def style_chart(fig):

    fig.update_layout(
        height=380,

        # Background
        paper_bgcolor="#E8F1FF",
        plot_bgcolor="#E8F1FF",

        # All general text
        font=dict(
            color="black",
            size=13
        ),

        # Chart title
        title=dict(
            font=dict(
                color="black",
                size=18
            )
        ),

        # X-axis
        xaxis=dict(
            title_font=dict(color="black", size=14),
            tickfont=dict(color="black", size=12),
            showgrid=False,
            zeroline=False
        ),

        # Y-axis
        yaxis=dict(
            title_font=dict(color="black", size=14),
            tickfont=dict(color="black", size=12),
            showgrid=True,
            gridcolor="#CFDDF0",
            zeroline=False
        ),

        # Legend
        legend=dict(
            font=dict(color="black", size=12)
        ),

        # Margins
        margin=dict(
            l=35,
            r=25,
            t=65,
            b=45
        )
    )

    # Data labels
    fig.update_traces(
        textfont=dict(
            color="black",
            size=12
        )
    )

    return fig


def show_chart(title, fig):

    # Streamlit card with matching border
    with st.container(border=True):

        st.subheader(title)

        fig = style_chart(fig)

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False}
        )


# ==================================================
# 9. CHART 1 & 2
# ==================================================

col1, col2 = st.columns(2)

with col1:

    dept_data = (
        filtered_df.groupby("Department")
        .agg(
            Employees_Left=("Attrition_Flag", "sum")
        )
        .reset_index()
    )

    fig1 = px.bar(
        dept_data,
        x="Department",
        y="Employees_Left",
        color="Department",
        text="Employees_Left",
        title="Employees Left by Department",
        template="plotly_white"
    )

    fig1.update_layout(showlegend=False)

    show_chart(
        "1. Department-wise Attrition",
        fig1
    )


with col2:

    age_data = (
        filtered_df.groupby("Age_Group", observed=True)
        .agg(
            Total_Employees=("Attrition_Flag", "count"),
            Employees_Left=("Attrition_Flag", "sum")
        )
        .reset_index()
    )

    age_data = age_data[
        age_data["Total_Employees"] > 0
    ].copy()

    age_data["Attrition_Rate"] = (
        age_data["Employees_Left"] /
        age_data["Total_Employees"] * 100
    )

    fig2 = px.bar(
        age_data,
        x="Age_Group",
        y="Attrition_Rate",
        color="Age_Group",
        text=age_data["Attrition_Rate"].round(2),
        title="Attrition Rate by Age Group",
        template="plotly_white"
    )

    fig2.update_layout(
        showlegend=False,
        yaxis_title="Attrition Rate (%)"
    )

    show_chart(
        "2. Age Group-wise Attrition",
        fig2
    )


st.markdown("---")


# ==================================================
# 10. CHART 3 & 4
# ==================================================

col3, col4 = st.columns(2)

with col3:

    gender_data = (
        filtered_df.groupby("Gender")
        .agg(
            Employees_Left=("Attrition_Flag", "sum")
        )
        .reset_index()
    )

    gender_data = gender_data[
        gender_data["Employees_Left"] > 0
    ]

    fig3 = px.pie(
        gender_data,
        names="Gender",
        values="Employees_Left",
        hole=0.45,
        title="Employees Left by Gender",
        template="plotly_white"
    )

    show_chart(
        "3. Gender-wise Attrition",
        fig3
    )


with col4:

    jobrole_data = (
        filtered_df.groupby("JobRole")
        .agg(
            Employees_Left=("Attrition_Flag", "sum")
        )
        .reset_index()
        .sort_values("Employees_Left", ascending=True)
    )

    fig4 = px.bar(
        jobrole_data,
        x="Employees_Left",
        y="JobRole",
        orientation="h",
        color="Employees_Left",
        text="Employees_Left",
        title="Employees Left by Job Role",
        template="plotly_white"
    )

    show_chart(
        "4. Job Role-wise Attrition",
        fig4
    )


st.markdown("---")


# ==================================================
# 11. CHART 5 & 6
# ==================================================

col5, col6 = st.columns(2)

with col5:

    overtime_data = (
        filtered_df.groupby("OverTime")
        .agg(
            Employees_Left=("Attrition_Flag", "sum")
        )
        .reset_index()
    )

    fig5 = px.bar(
        overtime_data,
        x="OverTime",
        y="Employees_Left",
        color="OverTime",
        text="Employees_Left",
        title="Employees Left by Overtime",
        template="plotly_white"
    )

    fig5.update_layout(showlegend=False)

    show_chart(
        "5. Overtime-wise Attrition",
        fig5
    )


with col6:

    salary_data = (
        filtered_df.groupby("Department")
        .agg(
            Average_Salary=("MonthlyIncome", "mean")
        )
        .reset_index()
    )

    fig6 = px.bar(
        salary_data,
        x="Department",
        y="Average_Salary",
        color="Department",
        text="Average_Salary",
        title="Average Monthly Salary by Department",
        template="plotly_white"
    )

    fig6.update_layout(
        showlegend=False,
        yaxis_title="Average Monthly Salary (₹)"
    )

    show_chart(
        "6. Monthly Salary Analysis",
        fig6
    )


# ==================================================
# 12. EMPLOYEE DETAILS
# ==================================================

st.markdown("---")

st.header("Employee Attrition Details")

show_data = st.checkbox("Show Employee Data")

if show_data:

    st.dataframe(
        filtered_df,
        use_container_width=True
    )


# ==================================================
# 13. FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    """
    <center>
        <p style="color:gray;">
        Employee Attrition Analysis Dashboard |
        Python | Pandas | Plotly | Streamlit
        </p>
    </center>
    """,
    unsafe_allow_html=True
)
