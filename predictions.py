import pickle
import pandas as pd
import numpy as np


# =========================
# LOAD MODELS
# =========================

with open("lightgbm_model.pkl", "rb") as f:
    m_lgb = pickle.load(f)

with open("xgboost_model.pkl", "rb") as f:
    m_xgb = pickle.load(f)

with open("label_encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

with open("feature_columns.pkl", "rb") as f:
    features = pickle.load(f)

with open("ensemble_weights.pkl", "rb") as f:
    weights = pickle.load(f)



# =========================
# PREPROCESS FUNCTION
# =========================

def preprocess(df):

    df = df.copy()


    # Load datasets
    stores = pd.read_csv("stores.csv")
    oil = pd.read_csv("oil.csv")
    holidays = pd.read_csv("holidays_events.csv")


    # Date conversion
    df["date"] = pd.to_datetime(df["date"])
    oil["date"] = pd.to_datetime(oil["date"])
    holidays["date"] = pd.to_datetime(holidays["date"])



    # =========================
    # STORE MERGE
    # =========================

    df = df.merge(
        stores,
        on="store_nbr",
        how="left"
    )



    # =========================
    # OIL FEATURES
    # =========================

    oil = (
        oil
        .set_index("date")
        .resample("D")
        .mean()
        .interpolate()
        .reset_index()
    )


    oil["oil_roll_7"] = (
        oil["dcoilwtico"]
        .rolling(
            window=7,
            min_periods=1
        )
        .mean()
    )


    oil["oil_fwt_1"] = (
        oil["dcoilwtico"]
        .shift(-1)
        .ffill()
    )


    oil["oil_fwt_3"] = (
        oil["dcoilwtico"]
        .shift(-3)
        .ffill()
    )


    df = df.merge(
        oil[
            [
                "date",
                "dcoilwtico",
                "oil_roll_7",
                "oil_fwt_1",
                "oil_fwt_3"
            ]
        ],
        on="date",
        how="left"
    )



    # =========================
    # DATE FEATURES
    # =========================

    df["day"] = df["date"].dt.day

    df["dayofweek"] = (
        df["date"]
        .dt.dayofweek
    )


    df["weekend"] = (
        df["dayofweek"] >= 5
    ).astype(int)


    df["isweekend"] = df["weekend"]


    df["is_payday"] = (
        (df["day"] == 1) |
        (df["date"].dt.is_month_end)
    ).astype(int)



    # =========================
    # HOLIDAY FEATURE
    # =========================

    df["is_holiday"] = (
        df["date"]
        .isin(holidays["date"])
        .astype(int)
    )



    # =========================
    # CATEGORY HANDLING
    # =========================

    cat_cols = [
        "family",
        "city",
        "state",
        "type"
    ]


    for col in cat_cols:

        if col in df.columns:

            df[col] = df[col].astype(str)


            if col in encoders:

                categories = (
                    encoders[col]
                    .classes_
                )


                df[col] = pd.Categorical(
                    df[col],
                    categories=categories
                )



    # =========================
    # MISSING VALUES FIX
    # =========================

    # Numeric columns
    num_cols = df.select_dtypes(
        include=[
            "int64",
            "float64"
        ]
    ).columns


    df[num_cols] = (
        df[num_cols]
        .fillna(0)
    )



    # Category columns
    cat_cols = df.select_dtypes(
        include=["category"]
    ).columns


    for col in cat_cols:

        if "missing" not in df[col].cat.categories:

            df[col] = (
                df[col]
                .cat.add_categories(
                    ["missing"]
                )
            )


        df[col] = (
            df[col]
            .fillna("missing")
        )



    # =========================
    # FEATURE ALIGNMENT
    # =========================

    for col in features:

        if col not in df.columns:

            df[col] = 0



    df = df[features]


    return df




# =========================
# PREDICTION FUNCTION
# =========================

def predict(df):

    X = preprocess(df)


    # LightGBM
    p_lgb = m_lgb.predict(X)


    # XGBoost
    p_xgb = m_xgb.predict(X)



    # Ensemble prediction
    pred = (
        weights[0] * p_lgb +
        weights[1] * p_xgb
    )


    # Remove negative values
    pred = np.clip(
        pred,
        0,
        None
    )


    return pred




# =========================
# TEST RUN
# =========================

if __name__ == "__main__":


    test = pd.read_csv(
        "test.csv"
    )


    prediction = predict(test)


    output = pd.DataFrame(
        {
            "id": test["id"],
            "sales": prediction
        }
    )


    output.to_csv(
        "prediction_output.csv",
        index=False
    )


    print(
        "Prediction completed successfully!"
    )


    print(
        output.head()
    )