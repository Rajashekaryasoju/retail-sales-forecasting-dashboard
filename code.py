print("FORECAST PROJECT")

import pandas as pd
import os
import numpy as np
import glob
import datetime as dt
import seaborn as sns
import matplotlib.pyplot as plt
import lightgbm as lgb
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import pickle








folder_path = r"C:\forecast project ds"

train = pd.read_csv(os.path.join(folder_path, "train.csv"))
test = pd.read_csv(os.path.join(folder_path, "test.csv"))
stores = pd.read_csv(os.path.join(folder_path, "stores.csv"))
oil = pd.read_csv(os.path.join(folder_path, "oil.csv"))
transactions = pd.read_csv(os.path.join(folder_path, "transactions.csv"))
holidays = pd.read_csv(os.path.join(folder_path, "holidays_events.csv"))

#to check data 

print("\nTRAIN")
print(train.head())
print(train.shape)

print("\nTEST")
print(test.head())

print("\nSTORES")
print(stores.head())

print("\nOIL")
print(oil.head())

print("\nTRANSACTIONS")
print(transactions.head())

print("\nHOLIDAYS")
print(holidays.head())

#to find all the data combine train and test data to eda

df =pd.concat([train,test],sort=False)
print(df.head())
print(df.shape)

#reset the index
df_reset= df.sort_values(['store_nbr','sales']).reset_index(drop=True)


print(train.info())

train['date'] = pd.to_datetime(train["date" ])
print(train["date"])
test["date"] = pd.to_datetime(test["date"])
oil["date"] = pd.to_datetime(oil["date"])
stores["store_nbr"] = stores["store_nbr"].astype(int)


print(train.describe())

#to chech the duplicated sum

train.duplicated().sum()
test.duplicated().sum()

print(df["date"])

df =pd.concat([train,test],sort=False)
print(df.head())
df['date'] = pd.to_datetime(df["date" ])
print(df["date"])


print(df["date"].max())

#get the years

print(df["date"].dt.year.unique())

print(df.groupby(df["date"].dt.year)["sales"].sum())

print(df.groupby(df["date"].dt.month)['sales'].sum())



sns.histplot(df["sales"].dropna(), bins=50)
plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Count")
# Save the figure
plt.savefig("sales_distribution.png")  

print("Graph saved as sales_distribution.png")

daily_sales = df.groupby("date")["sales"].sum().reset_index()
print(daily_sales)
plt.figure(figsize=(14,5))
plt.plot(daily_sales["date"],daily_sales["sales"],color ='darkblue')
plt.title("daily sales vs date")
plt.xlabel("date")
plt.ylabel("total_sales")
plt.grid(alpha = 0.3)

plt.savefig("daily sales vs date")

df['weekend'] = ( df['date'].dt.dayofweek>=5).astype(int)
print(df["weekend"])

plt.figure(figsize = (6,4))
sns.boxplot(x = "weekend" ,y ="sales" , data = df)

plt.savefig("weekend")
oil["date"] = pd.to_datetime(oil["date"])

# Convert daily oil prices
oil_daily = oil.set_index("date").resample("D").mean().reset_index()

print(oil_daily)

# Merge oil data with sales data
merged_oil = df.merge(oil_daily, on="date", how="left")

# Create scatter plot
plt.figure(figsize=(10,5))

sns.scatterplot(
    x="dcoilwtico",
    y="sales",
    data=merged_oil.sample(5000),
    alpha=0.3
)

plt.title("Oil Prices vs Sales")
plt.xlabel("Oil Prices (dcoilwtico)")
plt.ylabel("Sales")
plt.grid(alpha=0.3)

# Save plot
plt.savefig("oil_prices_vs_sales.png", dpi=300, bbox_inches="tight")

# Display
#plt.show()

train_data = df[df['date']>= '2017-04-01'].reset_index(drop =True)
test_data = test.copy()

last_30_days = train_data[train_data['date'] >= '2017-05-16']
inactive_stats=last_30_days.groupby(['store_nbr','family'])['sales'].sum().reset_index()
train_dead_keys = set(zip(
    inactive_stats[inactive_stats['sales'] == 0 ]['store_nbr'],
    inactive_stats[inactive_stats['sales'] == 0 ]['family']

))

print(f"identified{len(train_dead_keys)} store family combinations with zero sales for 90 days")

oil_data = oil.set_index('date').resample('D').mean().interpolate(limit_direction ='both').reset_index()
oil_data['oil_roll_7'] = oil_data['dcoilwtico'].rolling(7,min_periods=1).mean()
oil_data['oil_fwt_1'] = oil_data['dcoilwtico'].shift(-1).fillna(method ='ffill')
oil_data['oil_fwt_3'] = oil_data['dcoilwtico'].shift(-3).fillna(method ='ffill')
oil_data['oil_roll_7'] = oil_data['dcoilwtico'].shift(-7).fillna(method ='ffill')

def merge_base(dp):
    dp = dp.merge(stores,on ='store_nbr', how = 'left')
    dp = dp.merge(oil_data,on ='date', how = 'left')
    return dp

train_data = merge_base(train_data)
test_data = merge_base(test_data)

print(train_data.head())

# Create a function for the holiday indicator

def apply_holidays(dp):

    dp["is_holiday"] = 0

    for _, h in holidays.iterrows():

        if h["locale"] == "National":
            dp.loc[dp["date"] == h["date"], "is_holiday"] = 1

        elif h["locale"] == "Regional":
            dp.loc[
                (dp["date"] == h["date"]) &
                (dp["state"] == h["locale_name"]),
                "is_holiday"
            ] = 1

        elif h["locale"] == "Local":
            dp.loc[
                (dp["date"] == h["date"]) &
                (dp["city"] == h["locale_name"]),
                "is_holiday"
            ] = 1

    # Remove holidays for Work Day entries
    for _, wd in holidays[holidays["type"] == "Work Day"].iterrows():
        dp.loc[dp["date"] == wd["date"], "is_holiday"] = 0

    return dp


# Apply the function
train_data = apply_holidays(train_data)
test_data = apply_holidays(test_data)


def create_temporal_features(dp):

    dp["day"] = dp["date"].dt.day

    dp["dayofweek"] = dp["date"].dt.dayofweek

    dp["isweekend"] = (dp["dayofweek"] >= 5).astype(int)

    dp["is_payday"] = (
        (dp["day"] == 1) | (dp["date"].dt.is_month_end)
    ).astype(int)

    return dp


# Apply the function
train_data = create_temporal_features(train_data)
test_data = create_temporal_features(test_data)

print(train_data.head())
# Combine train and test datasets
dp_all = pd.concat([train_data, test_data], ignore_index=True)

# Sales from 21 days ago (3 weeks) -> lag feature
dp_all["sales_lag_21"] = (
    dp_all.groupby(["store_nbr", "family"])["sales"]
    .shift(21)
)

# Sales from 28 days ago (4 weeks) -> lag feature
dp_all["sales_lag_28"] = (
    dp_all.groupby(["store_nbr", "family"])["sales"]
    .shift(28)
)

# Calculate the 7-day rolling average based on the 21-day lag
dp_all["sales_roll_21_7"] = (
    dp_all.groupby(["store_nbr", "family"])["sales_lag_21"]
    .transform(lambda x: x.rolling(7, min_periods=1).mean())
)

# Calculate the 3-day rolling average of onpromotion
dp_all["promo_roll_3"] = (
    dp_all.groupby(["store_nbr", "family"])["onpromotion"]
    .transform(lambda x: x.rolling(3, min_periods=1).mean())
)

# Split the combined dataset back into train and test
train_data = dp_all[
    dp_all["date"] < "2017-08-16"
].dropna(subset=["sales_lag_28"])

# Test set starts from August 16, 2017
test_data = dp_all[
    dp_all["date"] >= "2017-08-16"
]





# List the categorical columns
cats = ["family", "city", "state", "type"]

for col in cats:

    le = LabelEncoder()

    # Fit on both train and test to avoid unseen categories
    all_vals = pd.concat(
        [train_data[col], test_data[col]],
        axis=0
    ).fillna("unknown")

    le.fit(all_vals)

    train_data[col] = le.transform(
        train_data[col].fillna("unknown")
    )

    test_data[col] = le.transform(
        test_data[col].fillna("unknown")
    )
print(train_data.columns)
features = [
    'store_nbr',
    'family',
    'onpromotion',
    'weekend',
    'city',
    'state',
    'type',
    'cluster',
    'dcoilwtico',
    'oil_roll_7',
    'oil_fwt_1',
    'oil_fwt_3',
    'is_holiday',
    'day',
    'dayofweek',
    'isweekend',
    'is_payday'
]

cat_idx = ['family','city','state','type','cluster','store_nbr']

x_all = train_data[features]
y_all = train_data['sales']

# ==========================
# Train / Validation Split
# ==========================

split_date = pd.Timestamp("2017-07-31")

train_mask = train_data["date"] <= split_date
val_mask = (
    (train_data["date"] > split_date) &
    (train_data["date"] < pd.Timestamp("2017-08-16"))
)

# Columns not used for training

features = [
    "store_nbr",
    "family",
    "onpromotion",
    "weekend",
    "city",
    "state",
    "type",
    "cluster",
    "dcoilwtico",
    "oil_roll_7",
    "oil_fwt_1",
    "oil_fwt_3",
    "is_holiday",
    "day",
    "dayofweek",
    "isweekend",
    "is_payday",
]

X_all = train_data[features].copy()
y_all = train_data["sales"]
# Keep only columns that actually exist


# Create feature matrix and target

X_train = X_all.loc[train_mask].copy()
X_val = X_all.loc[val_mask].copy()

y_train = y_all.loc[train_mask]
y_val = y_all.loc[val_mask]

# Create test features with same columns
test_final = test_data.tail(len(test)).copy()

# Create test feature matrix
X_test = test_final[X_train.columns].copy()

print(f"Train set size: {len(X_train)}")
print(f"Validation set size: {len(X_val)}")

# ==========================
## ==========================================================
# Convert categorical columns for LightGBM
# ==========================================================

from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import pandas as pd

cat_cols = ["family", "city", "state", "type"]
cat_cols = [c for c in cat_cols if c in X_train.columns]

# Convert categorical columns to category dtype (LightGBM)
for col in cat_cols:
    X_train[col] = X_train[col].astype("category")
    X_val[col] = X_val[col].astype("category")
    X_test[col] = X_test[col].astype("category")


# ==========================================================
# Train LightGBM
# ==========================================================

m_lgb = lgb.LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.01,
    num_leaves=63,
    random_state=42,
    n_jobs=-1
)

m_lgb.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    categorical_feature=cat_cols,
    callbacks=[
        lgb.early_stopping(50),
        lgb.log_evaluation(100)
    ]
)

print("LightGBM Training Completed!")

# ==========================================================
# Prepare data for XGBoost (Label Encoding)
# ==========================================================

X_tr_x = X_train.copy()
X_val_x = X_val.copy()
X_te_x = test_final[X_train.columns].copy()

# Convert categorical columns to string
for col in cat_cols:
    X_tr_x[col] = X_tr_x[col].astype(str)
    X_val_x[col] = X_val_x[col].astype(str)
    X_te_x[col] = X_te_x[col].astype(str)

# ==========================================================
# Label Encoding
# ==========================================================

encoders = {}

for col in cat_cols:

    le = LabelEncoder()

    all_values = pd.concat([
        X_tr_x[col],
        X_val_x[col],
        X_te_x[col]
    ], axis=0)

    le.fit(all_values)

    X_tr_x[col] = le.transform(X_tr_x[col])
    X_val_x[col] = le.transform(X_val_x[col])
    X_te_x[col] = le.transform(X_te_x[col])

    encoders[col] = le

print("Label Encoding Completed!")
import numpy as np




# Convert predictions from log scale to original scale
p_lgb_val = m_lgb.predict(X_val)

# ==========================================================
# Train XGBoost
# ==========================================================

m_xgb = xgb.XGBRegressor(
    n_estimators=800,
    learning_rate=0.04,
    max_depth=7,
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)

m_xgb.fit(
    X_tr_x,
    y_train,
    eval_set=[(X_val_x, y_val)],
    verbose=False
)

print("XGBoost Training Completed!")
p_xgb_val = m_xgb.predict(X_val_x)

# RMSLE
def rmsle(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)
    return np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))

print("========== DEBUG ==========")
print("NaN in y_val:", np.isnan(y_val).any())
print("NaN in p_lgb_val:", np.isnan(p_lgb_val).any())
print("NaN in p_xgb_val:", np.isnan(p_xgb_val).any())

print("Min y_val:", np.min(y_val))
print("Min p_lgb_val:", np.min(p_lgb_val))
print("Min p_xgb_val:", np.min(p_xgb_val))
print("===========================")

# Search for best ensemble weights
best_score = float("inf")
best_w = None

for w1 in np.arange(0.10, 0.71, 0.05):

    w2 = 1 - w1

    pred = w1 * p_lgb_val + w2 * p_xgb_val

    pred = np.clip(pred, 0, None)

    score = rmsle(y_val, pred)

    print(f"w1={w1:.2f}, w2={w2:.2f}, score={score}")

    if np.isnan(score):
        continue

    if score < best_score:
        best_score = score
        best_w = [w1, w2]

# If no valid weights are found
if best_w is None:
    print("WARNING: No valid ensemble weights found.")
    print("Using default weights (0.5, 0.5).")

    best_w = [0.5, 0.5]
    best_score = rmsle(
        y_val,
        np.clip(0.5 * p_lgb_val + 0.5 * p_xgb_val, 0, None)
    )

print("\nBest Ensemble")
print(f"LightGBM Weight : {best_w[0]:.2f}")
print(f"XGBoost Weight  : {best_w[1]:.2f}")
print(f"Best RMSLE      : {best_score:.6f}")

# Generate ensemble predictions on test set


p_lgb_test = m_lgb.predict(X_test)
p_xgb_test = m_xgb.predict(X_te_x)

pred = (
    best_w[0] * p_lgb_test +
    best_w[1] * p_xgb_test
)

pred = np.clip(pred, 0, None)

true_dead_keys = train_dead_keys

test_final["sales"] = pred

print("Applying the safe post processing rules")

def apply_rules(row):
    if (row["store_nbr"], row["family"]) in true_dead_keys:
        return 0.0
    return row["sales"]

test_final["sales"] = test_final.apply(apply_rules, axis=1)

dead_matrix = pd.DataFrame(
    0,
    index=test_final["store_nbr"].unique(),
    columns=test_final["family"].unique()
)

for store, family in true_dead_keys:
    if store in dead_matrix.index and family in dead_matrix.columns:
        dead_matrix.loc[store, family] = 1

plt.figure(figsize=(16, 9))
sns.heatmap(
    dead_matrix,
    cmap="Reds",
    cbar_kws={"label": "Dead combination (1=yes)"}
)

plt.title("store_nbr vs product_family")
plt.xlabel("product_family")
plt.ylabel("store number")
plt.savefig("store_nbr vs product_famil")
plt.show()

importance = m_lgb.feature_importances_

feat_imp = (
    pd.Series(importance, index=X_train.columns)
    .sort_values(ascending=False)
)

plt.figure(figsize=(10,6))
feat_imp.head(25).plot(kind="bar")
plt.title("LightGBM Top 25 Features")
plt.savefig("LightGBM")
plt.show()

# ==========================
# XGBoost Feature Importance
# ==========================

importance = m_xgb.feature_importances_

feat_imp = (
    pd.Series(importance, index=X_train.columns)
    .sort_values(ascending=False)
)

plt.figure(figsize=(10,6))
feat_imp.head(25).plot(kind="bar")
plt.title("XGBoost Top 25 Features")
plt.savefig("XGBoost Top 25 Features")
plt.show()



submission = pd.DataFrame({
    "id": test["id"].astype(int),
    "sales": test_final["sales"].values
})

submission.to_csv("submission.csv", index=False)

print("submission.csv created successfully!")
print(submission.head())


# Ensemble weights
w1 = 0.6
w2 = 0.4

# Ensemble prediction
pred_val = (
    w1 * p_lgb_val +
    w2 * p_xgb_val
)


print("y_val shape:", y_val.shape)
print("pred_val shape:", pred_val.shape)

print("NaN in pred_val:", np.isnan(pred_val).sum())
print("Inf in pred_val:", np.isinf(pred_val).sum())

print("Max prediction:", np.nanmax(pred_val))
print("Min prediction:", np.nanmin(pred_val))


# Evaluation
mae = mean_absolute_error(y_val, pred_val)
rmse = np.sqrt(mean_squared_error(y_val, pred_val))
r2 = r2_score(y_val, pred_val)

print("Validation Metrics")
print("-" * 30)
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

rmsle_value = rmsle(y_val, pred_val)

metrics = {
    "MAE": mae,
    "RMSE": rmse,
    "RMSLE": rmsle_value,
    "R2 Score": r2
}
 


pickle.dump(metrics,open("metrics.pkl","wb"))
metrics = pickle.load(open("metrics.pkl","rb"))
print(metrics)



# ==============================
# Save Label Encoders
# ==============================
with open("label_encoders.pkl", "wb") as file:
    pickle.dump(encoders, file)

print("Label encoders saved successfully")


# ==============================
# Save LightGBM Model
# ==============================
with open("lightgbm_model.pkl", "wb") as file:
    pickle.dump(m_lgb, file)

print("LightGBM model is saved successfully")


# ==============================
# Save XGBoost Model
# ==============================
with open("xgboost_model.pkl", "wb") as file:
    pickle.dump(m_xgb, file)

print("XGBoost model is saved successfully")


# ==============================
# Save Ensemble Weights
# ==============================
with open("ensemble_weights.pkl", "wb") as file:
    pickle.dump(best_w, file)

print("Ensemble weights are saved successfully")


# ==============================
# Save Feature Columns
# ==============================
features = X_train.columns.tolist()

print("FINAL FEATURES TO SAVE:")
print(features)

with open("feature_columns.pkl", "wb") as file:
    pickle.dump(features, file)

print("feature_columns.pkl saved")