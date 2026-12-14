import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AutoValue AI",
    page_icon="🚘",
    layout="wide"
)

# ---------------- DARK THEME ----------------

st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: #f1f5f9;
}
h1,h2,h3,h4,p,label {
    color: #f1f5f9 !important;
}
.block-container {
    padding-top: 2rem;
}
div[data-testid="stMetric"] {
    background: linear-gradient(145deg,#172338,#1e293b);
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 15px;
}
div[data-testid="stMetricValue"] {
    color: #38bdf8 !important;
}
div.stButton > button {
    background: linear-gradient(90deg,#2563eb,#0891b2);
    color: white !important;
    border: none;
    border-radius: 10px;
    height: 3.2em;
    font-weight: bold;
}
section[data-testid="stSidebar"] {
    background: #111c2e;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #e2e8f0 !important;
}
hr {
    border-color: #334155;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD FILES ----------------

@st.cache_resource
def load_model():
    return joblib.load("car_price_model.pkl")


@st.cache_data
def load_dataset():
    return pd.read_csv("car data.csv/car data.csv")


@st.cache_data
def load_model_info():
    try:
        return joblib.load("model_info.pkl")
    except Exception:
        return {}


model = load_model()
df = load_dataset()
model_info = load_model_info()

model_name = model_info.get("model_name", "Regression Model")


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("🚘 AutoValue AI")
    st.caption("SMART VEHICLE VALUATION")
    st.divider()

    st.subheader("About")
    st.write("AI-powered used car resale valuation.")

    st.subheader("Algorithm")
    st.write(model_name)

    if "r2_score" in model_info:
        st.metric("Model R²", f"{model_info['r2_score']:.2%}")

    st.divider()
    st.caption("CodeAlpha Data Science Internship")


# ---------------- HEADER ----------------

st.title("🚗 AutoValue AI")
st.markdown("### Intelligent Used Car Price Estimator")

st.write(
    "Estimate resale value using vehicle specifications "
    "and machine learning."
)

st.divider()


# ---------------- IMAGE UPLOAD ----------------

st.subheader("📸 Vehicle Preview")

uploaded_image = st.file_uploader(
    "Upload vehicle photo (optional)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_image:
    try:
        image = Image.open(uploaded_image)
        st.image(image, caption="Uploaded Vehicle", width=400)
        st.info("Image preview only; no automatic image recognition.")
    except Exception:
        st.error("Invalid image file.")

st.divider()


# ---------------- VEHICLE DETAILS ----------------

st.subheader("⚙️ Vehicle Specifications")

col1, col2, col3 = st.columns(3)

car_names = sorted(df["Car_Name"].dropna().unique().tolist())
years = sorted(df["Year"].dropna().unique().tolist(), reverse=True)

with col1:
    car_name = st.selectbox(
        "Search / Select Car Model",
        car_names,
        index=None,
        placeholder="Type car name to search..."
    )

    year = st.selectbox("Manufacturing Year", years)

    present_price = st.number_input(
        "Present Showroom Price (Lakhs)",
        min_value=0.1,
        max_value=200.0,
        value=5.0,
        step=0.1
    )

with col2:
    kms_driven = st.number_input(
        "Kilometers Driven",
        min_value=0,
        max_value=1000000,
        value=25000,
        step=1000
    )

    fuel_type = st.selectbox(
        "Fuel Type",
        sorted(df["Fuel_Type"].dropna().unique())
    )

    transmission = st.selectbox(
        "Transmission",
        sorted(df["Transmission"].dropna().unique())
    )

with col3:
    selling_type = st.selectbox(
        "Seller Type",
        sorted(df["Selling_type"].dropna().unique())
    )

    owner = st.selectbox(
        "Previous Owners",
        sorted(df["Owner"].dropna().unique())
    )

    st.info("Choose vehicle specifications carefully.")

st.divider()


# ---------------- PREDICTION ----------------

if st.button("🔮 ESTIMATE RESALE PRICE", use_container_width=True):

    if car_name is None:
        st.warning("Please select a car model.")

    else:
        input_data = pd.DataFrame([{
            "Car_Name": car_name,
            "Year": year,
            "Present_Price": present_price,
            "Driven_kms": kms_driven,
            "Fuel_Type": fuel_type,
            "Selling_type": selling_type,
            "Transmission": transmission,
            "Owner": owner
        }])

        try:
            prediction = max(0, float(model.predict(input_data)[0]))

            st.session_state["prediction"] = prediction
            st.session_state["selected_car"] = car_name
            st.session_state["selected_year"] = year

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# ---------------- RESULTS ----------------

if "prediction" in st.session_state:

    st.success("Valuation completed")

    st.metric(
        "Estimated Selling Price",
        f"₹ {st.session_state['prediction']:.2f} Lakhs"
    )

    c1, c2 = st.columns(2)

    c1.metric("Selected Vehicle", st.session_state["selected_car"])
    c2.metric("Manufacturing Year", st.session_state["selected_year"])

    st.caption(
        "Estimate only. Actual resale prices depend on condition, "
        "location, service history and market demand."
    )


# =========================================================
# DARK CHART HELPER
# =========================================================

def dark_chart(figsize=(8, 4)):

    fig, ax = plt.subplots(figsize=figsize)

    fig.patch.set_facecolor("#111c2e")
    ax.set_facecolor("#111c2e")

    ax.tick_params(colors="#cbd5e1")
    ax.xaxis.label.set_color("#cbd5e1")
    ax.yaxis.label.set_color("#cbd5e1")
    ax.title.set_color("#f1f5f9")

    for spine in ax.spines.values():
        spine.set_color("#334155")

    ax.grid(
        axis="y",
        color="#334155",
        linestyle="--",
        alpha=0.5
    )

    ax.set_axisbelow(True)

    return fig, ax


# =========================================================
# ADVANCED DATASET ANALYTICS
# =========================================================

st.divider()
st.header("📊 Advanced Dataset Analytics")

total_cars = len(df)


# =========================================================
# GRAPH 1: CORRELATION HEATMAP
# =========================================================

st.subheader("🔥 Feature Correlation Heatmap")

numeric_df = df.copy()

numeric_df["Car_Age"] = (
    pd.Timestamp.now().year - numeric_df["Year"]
)

numeric_df = numeric_df.drop(
    columns=["Car_Name", "Year"],
    errors="ignore"
)

numeric_df = pd.get_dummies(
    numeric_df,
    columns=["Fuel_Type", "Selling_type", "Transmission"],
    drop_first=True,
    dtype=int
)

corr = numeric_df.corr(numeric_only=True)

fig, ax = plt.subplots(figsize=(12, 8))

fig.patch.set_facecolor("#111c2e")
ax.set_facecolor("#111c2e")

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    center=0,
    linewidths=0.5,
    linecolor="#334155",
    ax=ax,
    annot_kws={"size": 9}
)

ax.set_title(
    "Feature Correlation Matrix",
    color="#f1f5f9",
    pad=15
)

ax.tick_params(colors="#cbd5e1")

plt.xticks(rotation=45, ha="right", color="#cbd5e1")
plt.yticks(rotation=0, color="#cbd5e1")

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.caption(
    "Correlation indicates linear association, not causation. "
    "Categorical features are represented using one-hot encoding."
)


# =========================================================
# GRAPH 2: FOUR SCATTER PLOTS
# =========================================================

st.subheader("📈 Selling Price vs Vehicle Features")

scatter_df = df.copy()

scatter_df["Car_Age"] = (
    pd.Timestamp.now().year - scatter_df["Year"]
)

scatter_features = [
    ("Present_Price", "Present Showroom Price (Lakhs)"),
    ("Driven_kms", "Kilometers Driven"),
    ("Car_Age", "Car Age (Years)"),
    ("Owner", "Previous Owners")
]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

fig.patch.set_facecolor("#111c2e")

for ax, (feature, xlabel) in zip(
    axes.flatten(),
    scatter_features
):

    ax.set_facecolor("#111c2e")

    ax.scatter(
        scatter_df[feature],
        scatter_df["Selling_Price"],
        color="#38bdf8",
        alpha=0.75,
        s=45,
        edgecolors="white",
        linewidths=0.3
    )

    ax.set_xlabel(xlabel, color="#cbd5e1")
    ax.set_ylabel("Selling Price (Lakhs)", color="#cbd5e1")

    ax.set_title(
        f"Selling Price vs {feature}",
        color="#f1f5f9"
    )

    ax.tick_params(colors="#cbd5e1")

    ax.grid(
        color="#334155",
        linestyle="--",
        alpha=0.5
    )

    for spine in ax.spines.values():
        spine.set_color("#334155")

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)


# =========================================================
# GRAPH 3: FUEL TYPE DISTRIBUTION
# =========================================================

st.subheader("🚘 Cars by Fuel Type")

fuel_counts = df["Fuel_Type"].value_counts()
total_fuel = fuel_counts.sum()

fig, ax = dark_chart((9, 5))

bars = ax.bar(
    fuel_counts.index.astype(str),
    fuel_counts.values,
    color="#38bdf8",
    edgecolor="#e2e8f0"
)

ax.set_xlabel("Fuel Type")
ax.set_ylabel("Number of Cars")

ax.set_title(
    f"Fuel Distribution (Total: {total_fuel})"
)

for bar in bars:

    count = int(bar.get_height())
    percentage = count / total_fuel * 100

    ax.annotate(
        f"{count}\n({percentage:.1f}%)",
        (
            bar.get_x() + bar.get_width() / 2,
            bar.get_height()
        ),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        color="white",
        fontweight="bold"
    )

ax.set_ylim(
    0,
    max(fuel_counts.values) * 1.20
)

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.caption(
    " | ".join(
        f"{fuel}: {count} ({count / total_fuel:.1%})"
        for fuel, count in fuel_counts.items()
    )
)


# =========================================================
# GRAPH 4: SELLING PRICE DISTRIBUTION BY PRICE BAND
# =========================================================

st.subheader("💰 Selling Price Distribution by Price Band")

price_bins = [
    -np.inf, 1, 2, 3, 4, 5, np.inf
]

price_labels = [
    "₹0–1L",
    "₹1–2L",
    "₹2–3L",
    "₹3–4L",
    "₹4–5L",
    "Above ₹5L"
]

price_groups = pd.cut(
    df["Selling_Price"],
    bins=price_bins,
    labels=price_labels,
    right=False,
    ordered=True
)

price_counts = (
    price_groups
    .value_counts(sort=False)
    .reindex(price_labels, fill_value=0)
)

total_price_records = price_counts.sum()

fig, ax = dark_chart((12, 6))

bars = ax.bar(
    price_labels,
    price_counts.values,
    color="#3182bd",
    edgecolor="#e2e8f0",
    width=0.68
)

ax.set_xlabel("Selling Price Band (₹ lakhs)")
ax.set_ylabel("Number of Cars")

ax.set_title(
    "Selling Price Distribution by Price Band",
    color="#f1f5f9",
    fontsize=16,
    fontweight="bold",
    pad=15
)

for bar, count in zip(bars, price_counts.values):

    percentage = (
        count / total_price_records * 100
        if total_price_records
        else 0
    )

    ax.annotate(
        f"{count}\n({percentage:.1f}%)",
        (
            bar.get_x() + bar.get_width() / 2,
            bar.get_height()
        ),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color="white",
        fontsize=10,
        fontweight="bold"
    )

ax.set_ylim(
    0,
    max(price_counts.values.max(), 1) * 1.20
)

ax.tick_params(axis="x", rotation=0)

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.caption(
    f"{total_price_records} dataset records | "
    "Price bands are left-inclusive and right-exclusive. "
    "₹5L belongs to ₹4–5L; prices above ₹5L belong to Above ₹5L."
)


# =========================================================
# PROJECT DETAILS
# =========================================================

st.divider()
st.subheader("🧠 Project Overview")

a, b, c = st.columns(3)

a.metric("ML Task", "Regression")
b.metric("Algorithm", model_name)
c.metric("Dataset Records", len(df))

st.markdown("""
### Technologies

Python · Pandas · Scikit-learn · Streamlit · Joblib · Matplotlib · Seaborn

### Features

- Searchable car model selection
- Machine learning resale prediction
- Vehicle image preview
- Correlation heatmap
- Four-panel scatter analytics
- Fuel category analytics
- Selling price range analytics
""")

st.divider()

st.caption(
    "AutoValue AI | CodeAlpha Data Science Internship"
)