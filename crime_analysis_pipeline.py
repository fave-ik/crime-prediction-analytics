import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import ttest_rel


# file paths
CRIME_PATH = "district_Reported_Offences_Number.csv"
POP_PATH = "population_cleaned_long.csv"


# load the main crime dataset
df = pd.read_csv(CRIME_PATH)

# fix the shifted columns in the raw file
df.columns = list(df.columns[1:]) + ["Extra"]
df = df.reset_index().rename(columns={"index": "District"})
df = df.drop(columns=["Extra"])

# fix the column name with the stray apostrophe if it exists
if "Common Assault'" in df.columns:
    df = df.rename(columns={"Common Assault'": "Common Assault"})

# convert Month Year into datetime format
df["Month Year"] = pd.to_datetime(df["Month Year"], format="%b%y", errors="coerce")
df = df.dropna(subset=["Month Year"]).copy()

# create separate time features for modelling
df["Year"] = df["Month Year"].dt.year
df["Month"] = df["Month Year"].dt.month
df["Quarter"] = df["Month Year"].dt.quarter

# standardise district names
df["District"] = df["District"].astype(str).str.strip()


# load the population dataset
pop = pd.read_csv(POP_PATH)

# rename Region to District so both datasets use the same key
pop = pop.rename(columns={"Region": "District"})

# clean the important columns
pop["District"] = pop["District"].astype(str).str.strip()
pop["Year"] = pd.to_numeric(pop["Year"], errors="coerce")
pop["Population"] = pd.to_numeric(pop["Population"], errors="coerce")

# keep only valid rows
pop = pop.dropna(subset=["District", "Year", "Population"]).copy()
pop["Year"] = pop["Year"].astype(int)

# map SA4 region names to the district names used in the crime dataset
region_to_district = {
    "Central Queensland": "Capricornia",
    "Darling Downs - Maranoa": "Darling Downs",
    "Cairns": "Far North",
    "Gold Coast": "Gold Coast",
    "Ipswich": "Ipswich",
    "Logan - Beaudesert": "Logan",
    "Mackay - Isaac - Whitsunday": "Mackay Whitsunday",
    "Moreton Bay - North": "Moreton",
    "Moreton Bay - South": "Moreton",
    "Queensland - Outback": "South West",
    "Brisbane - North": "North Brisbane",
    "Brisbane - South": "South Brisbane",
    "Sunshine Coast": "Sunshine Coast",
    "Townsville": "Townsville",
    "Wide Bay": "Wide Bay Burnett"
}

pop["District"] = pop["District"].replace(region_to_district)

# combine population values at district-year level
pop_district = pop.groupby(["District", "Year"], as_index=False)["Population"].sum()


# EDA 1
# plot total property crime over time to see overall trend
time_series = (
    df.groupby("Month Year")["Offences Against Property"]
    .sum()
    .sort_index()
)

plt.figure(figsize=(10, 5))
plt.plot(time_series.index, time_series.values, linewidth=2)
plt.title("Trend of Property Crime Over Time")
plt.xlabel("Date")
plt.ylabel("Number of Offences")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# EDA 2
# compare the average size of key crime categories
crime_means = pd.Series({
    "Offences Against Property": df["Offences Against Property"].mean(),
    "Drug Offences": df["Drug Offences"].mean(),
    "Offences Against the Person": df["Offences Against the Person"].mean(),
    "Traffic and Related Offences": df["Traffic and Related Offences"].mean()
})

plt.figure(figsize=(8, 5))
plt.bar(crime_means.index, crime_means.values)
plt.title("Average Crime Categories")
plt.xlabel("Crime Type")
plt.ylabel("Average Number of Offences")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()


# build the baseline model
# this uses only district and simple time features
X_base = df[["District", "Year", "Month"]].copy()
y_base = df["Offences Against Property"].copy()

X_base = pd.get_dummies(X_base, columns=["District"], drop_first=True)

# convert boolean dummy columns into integers
bool_cols = X_base.select_dtypes(include="bool").columns
X_base[bool_cols] = X_base[bool_cols].astype(int)

X_train_base, X_test_base, y_train_base, y_test_base = train_test_split(
    X_base, y_base, test_size=0.2, random_state=42
)

baseline_model = LinearRegression()
baseline_model.fit(X_train_base, y_train_base)

y_pred_base = baseline_model.predict(X_test_base)

mae_base = mean_absolute_error(y_test_base, y_pred_base)
rmse_base = np.sqrt(mean_squared_error(y_test_base, y_pred_base))
r2_base = r2_score(y_test_base, y_pred_base)


# build the improved model
# here we add lag features and other crime variables
df_improved = df.sort_values(["District", "Month Year"]).copy()

# lag features help the model learn from previous months
df_improved["Lag1"] = df_improved.groupby("District")["Offences Against Property"].shift(1)
df_improved["Lag2"] = df_improved.groupby("District")["Offences Against Property"].shift(2)
df_improved["Lag3"] = df_improved.groupby("District")["Offences Against Property"].shift(3)

# rolling mean captures the recent short-term trend
df_improved["Roll3"] = (
    df_improved.groupby("District")["Offences Against Property"]
    .transform(lambda x: x.shift(1).rolling(3).mean())
)

df_improved = df_improved.dropna().copy()

X_improved = df_improved[[
    "District",
    "Year",
    "Month",
    "Quarter",
    "Offences Against the Person",
    "Drug Offences",
    "Traffic and Related Offences",
    "Miscellaneous Offences",
    "Other Offences",
    "Lag1",
    "Lag2",
    "Lag3",
    "Roll3"
]].copy()

y_improved = df_improved["Offences Against Property"].copy()

X_improved = pd.get_dummies(X_improved, columns=["District"], drop_first=True)

bool_cols = X_improved.select_dtypes(include="bool").columns
X_improved[bool_cols] = X_improved[bool_cols].astype(int)

X_train_improved, X_test_improved, y_train_improved, y_test_improved = train_test_split(
    X_improved, y_improved, test_size=0.2, random_state=42
)

# ridge regression helps control overfitting when many predictors are used
improved_model = Ridge(alpha=1.0)
improved_model.fit(X_train_improved, y_train_improved)

y_pred_improved = improved_model.predict(X_test_improved)

mae_improved = mean_absolute_error(y_test_improved, y_pred_improved)
rmse_improved = np.sqrt(mean_squared_error(y_test_improved, y_pred_improved))
r2_improved = r2_score(y_test_improved, y_pred_improved)


# build the heterogeneous model
# this version adds external population data
df_ext = df.merge(pop_district, on=["District", "Year"], how="left")
df_ext = df_ext.sort_values(["District", "Year", "Month Year"]).copy()

# fill population within each district so the yearly value carries across months
df_ext["Population"] = df_ext.groupby("District")["Population"].ffill()
df_ext["Population"] = df_ext.groupby("District")["Population"].bfill()

# create lag and rolling features again after the merge
df_ext["Property_Lag1"] = df_ext.groupby("District")["Offences Against Property"].shift(1)
df_ext["Property_Lag2"] = df_ext.groupby("District")["Offences Against Property"].shift(2)
df_ext["Property_Lag3"] = df_ext.groupby("District")["Offences Against Property"].shift(3)

df_ext["Property_Roll3"] = (
    df_ext.groupby("District")["Offences Against Property"]
    .transform(lambda x: x.shift(1).rolling(3).mean())
)

df_ext = df_ext.dropna().copy()

X_hf = df_ext[[
    "District",
    "Year",
    "Month",
    "Quarter",
    "Population",
    "Offences Against the Person",
    "Drug Offences",
    "Traffic and Related Offences",
    "Miscellaneous Offences",
    "Other Offences",
    "Property_Lag1",
    "Property_Lag2",
    "Property_Lag3",
    "Property_Roll3"
]].copy()

y_hf = df_ext["Offences Against Property"].copy()

X_hf = pd.get_dummies(X_hf, columns=["District"], drop_first=True)

bool_cols = X_hf.select_dtypes(include="bool").columns
X_hf[bool_cols] = X_hf[bool_cols].astype(int)

X_train_hf, X_test_hf, y_train_hf, y_test_hf = train_test_split(
    X_hf, y_hf, test_size=0.2, random_state=42
)

heterogeneous_model = Ridge(alpha=1.0)
heterogeneous_model.fit(X_train_hf, y_train_hf)

y_pred_hf = heterogeneous_model.predict(X_test_hf)

mae_hf = mean_absolute_error(y_test_hf, y_pred_hf)
rmse_hf = np.sqrt(mean_squared_error(y_test_hf, y_pred_hf))
r2_hf = r2_score(y_test_hf, y_pred_hf)


# show model results in one table
results = pd.DataFrame({
    "Model": ["Baseline", "Improved", "Heterogeneous"],
    "MAE": [mae_base, mae_improved, mae_hf],
    "RMSE": [rmse_base, rmse_improved, rmse_hf],
    "R2": [r2_base, r2_improved, r2_hf]
})

print("\nModel Performance\n")
print(results.round(4).to_string(index=False))


# compare model errors with paired t-tests
# this checks whether improvements are statistically meaningful
min_len_1 = min(len(y_test_base), len(y_test_improved))
min_len_2 = min(len(y_test_improved), len(y_test_hf))

error_base = np.abs(np.array(y_test_base)[:min_len_1] - np.array(y_pred_base)[:min_len_1])
error_improved_for_base = np.abs(np.array(y_test_improved)[:min_len_1] - np.array(y_pred_improved)[:min_len_1])

error_improved = np.abs(np.array(y_test_improved)[:min_len_2] - np.array(y_pred_improved)[:min_len_2])
error_hf = np.abs(np.array(y_test_hf)[:min_len_2] - np.array(y_pred_hf)[:min_len_2])

t_stat_1, p_value_1 = ttest_rel(error_base, error_improved_for_base)
t_stat_2, p_value_2 = ttest_rel(error_improved, error_hf)

print("\nStatistical Testing\n")
print(f"Improved vs Baseline -> t-statistic: {t_stat_1:.4f}, p-value: {p_value_1:.6e}")
print(f"Heterogeneous vs Improved -> t-statistic: {t_stat_2:.4f}, p-value: {p_value_2:.6e}")


# plot a correlation heatmap for key variables
heatmap_data = df_ext[[
    "Offences Against Property",
    "Population",
    "Offences Against the Person",
    "Drug Offences",
    "Traffic and Related Offences"
]].dropna()

corr_matrix = heatmap_data.corr()

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(corr_matrix, aspect="auto")

ax.set_xticks(np.arange(len(corr_matrix.columns)))
ax.set_yticks(np.arange(len(corr_matrix.index)))
ax.set_xticklabels(corr_matrix.columns, rotation=45, ha="right")
ax.set_yticklabels(corr_matrix.index)

for i in range(len(corr_matrix.index)):
    for j in range(len(corr_matrix.columns)):
        ax.text(j, i, f"{corr_matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)

fig.colorbar(im, ax=ax, label="Correlation")
ax.set_title("Correlation Heatmap: Key Contributors to Property Crime")
plt.tight_layout()
plt.show()


# prepare data for forecasting
df_forecast = df.merge(pop_district, on=["District", "Year"], how="left")
df_forecast = df_forecast.sort_values(["District", "Month Year"]).copy()

df_forecast["Population"] = df_forecast.groupby("District")["Population"].ffill()
df_forecast["Population"] = df_forecast.groupby("District")["Population"].bfill()

df_forecast["Property_Lag1"] = df_forecast.groupby("District")["Offences Against Property"].shift(1)
df_forecast["Property_Lag2"] = df_forecast.groupby("District")["Offences Against Property"].shift(2)
df_forecast["Property_Lag3"] = df_forecast.groupby("District")["Offences Against Property"].shift(3)

df_forecast["Property_Roll3"] = (
    df_forecast.groupby("District")["Offences Against Property"]
    .transform(lambda x: x.shift(1).rolling(3).mean())
)

df_forecast = df_forecast[[
    "District",
    "Month Year",
    "Year",
    "Month",
    "Quarter",
    "Population",
    "Property_Lag1",
    "Property_Lag2",
    "Property_Lag3",
    "Property_Roll3",
    "Offences Against Property"
]].dropna().copy()

feature_cols = [
    "District",
    "Year",
    "Month",
    "Quarter",
    "Population",
    "Property_Lag1",
    "Property_Lag2",
    "Property_Lag3",
    "Property_Roll3"
]

X_forecast = df_forecast[feature_cols].copy()
y_forecast = df_forecast["Offences Against Property"].copy()

X_forecast = pd.get_dummies(X_forecast, columns=["District"], drop_first=True)

bool_cols = X_forecast.select_dtypes(include="bool").columns
X_forecast[bool_cols] = X_forecast[bool_cols].astype(int)

# use earlier years for training and recent years for testing
split_year = 2019
train_mask = df_forecast["Year"] <= split_year
test_mask = df_forecast["Year"] > split_year

X_train_forecast = X_forecast.loc[train_mask].copy()
X_test_forecast = X_forecast.loc[test_mask].copy()
y_train_forecast = y_forecast.loc[train_mask].copy()
y_test_forecast = y_forecast.loc[test_mask].copy()

forecast_model = Ridge(alpha=1.0)
forecast_model.fit(X_train_forecast, y_train_forecast)

y_pred_forecast = forecast_model.predict(X_test_forecast)

mae_forecast = mean_absolute_error(y_test_forecast, y_pred_forecast)
rmse_forecast = np.sqrt(mean_squared_error(y_test_forecast, y_pred_forecast))
r2_forecast = r2_score(y_test_forecast, y_pred_forecast)

print("\nForecast Model Evaluation\n")
print(f"MAE  : {mae_forecast:.4f}")
print(f"RMSE : {rmse_forecast:.4f}")
print(f"R2   : {r2_forecast:.4f}")


# create a simple population projection for 2030
def project_population(pop_df, district, target_year=2030):
    district_pop = pop_df[pop_df["District"] == district].sort_values("Year").copy()

    if district_pop.empty:
        return np.nan

    district_pop = district_pop.drop_duplicates(subset=["Year"])

    if len(district_pop) >= 2:
        x = district_pop["Year"].values.astype(float)
        y = district_pop["Population"].values.astype(float)

        slope, intercept = np.polyfit(x, y, 1)
        pred = slope * target_year + intercept

        if pred > 0:
            return float(pred)

    return float(district_pop["Population"].iloc[-1])


# generate recursive forecasts for each district in 2030
history = df[[
    "District",
    "Month Year",
    "Year",
    "Month",
    "Quarter",
    "Offences Against Property"
]].copy()

history = history.sort_values(["District", "Month Year"]).copy()
districts = sorted(history["District"].dropna().unique())

future_predictions = []

for district in districts:
    district_hist = history[history["District"] == district].sort_values("Month Year").copy()

    if len(district_hist) < 3:
        continue

    property_values = district_hist["Offences Against Property"].tolist()
    pop_2030 = project_population(pop_district, district, 2030)

    if pd.isna(pop_2030):
        district_pop_hist = df_forecast[df_forecast["District"] == district]["Population"].dropna()
        if len(district_pop_hist) > 0:
            pop_2030 = float(district_pop_hist.iloc[-1])
        else:
            pop_2030 = float(df_forecast["Population"].median())

    for month in range(1, 13):
        quarter = ((month - 1) // 3) + 1

        lag1 = property_values[-1]
        lag2 = property_values[-2]
        lag3 = property_values[-3]
        roll3 = np.mean([lag1, lag2, lag3])

        row = pd.DataFrame([{
            "District": district,
            "Year": 2030,
            "Month": month,
            "Quarter": quarter,
            "Population": pop_2030,
            "Property_Lag1": lag1,
            "Property_Lag2": lag2,
            "Property_Lag3": lag3,
            "Property_Roll3": roll3
        }])

        row_encoded = pd.get_dummies(row, columns=["District"], drop_first=True)
        row_encoded = row_encoded.reindex(columns=X_train_forecast.columns, fill_value=0)

        pred_value = forecast_model.predict(row_encoded)[0]

        future_predictions.append({
            "District": district,
            "Forecast Date": pd.Timestamp(year=2030, month=month, day=1),
            "Year": 2030,
            "Month": month,
            "Quarter": quarter,
            "Projected_Population": pop_2030,
            "Predicted_Offences_Against_Property": pred_value
        })

        property_values.append(pred_value)

forecast_2030 = pd.DataFrame(future_predictions)
forecast_2030 = forecast_2030.sort_values(["District", "Forecast Date"]).copy()

print("\n2030 Forecast Sample\n")
print(forecast_2030.head(15).to_string(index=False))


# plot the top 3 districts with the highest forecasted averages
top3 = (
    forecast_2030.groupby("District")["Predicted_Offences_Against_Property"]
    .mean()
    .sort_values(ascending=False)
    .head(3)
    .index
)

plt.figure(figsize=(10, 5))

for district in top3:
    df_plot = forecast_2030[forecast_2030["District"] == district].sort_values("Forecast Date")

    plt.plot(
        df_plot["Forecast Date"],
        df_plot["Predicted_Offences_Against_Property"],
        marker="o",
        label=district
    )

plt.title("Forecasted Property Crime (Top 3 Districts - 2030)")
plt.xlabel("Date")
plt.ylabel("Number of Offences")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()