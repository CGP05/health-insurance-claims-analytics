import math

import pandas as pd
from sklearn.linear_model import GammaRegressor, LinearRegression

CSV_FILE = "insurance.csv"


def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    return df


# since the variable "smoker" was assigned str data type,
# it needs to be manually converted to Boolean data type
def convert_smoker_to_boolean(df: pd.DataFrame) -> pd.DataFrame:
    df["smoker"] = df["smoker"].map({"yes": True, "no": False})
    return df


# even though there is no illogical data in the dataset,
# this function would remove any illogical data if it were present
def remove_illogical_data(df: pd.DataFrame) -> pd.DataFrame:
    valid_data = ((df["age"] > 0) & (df["bmi"] > 0.0) & (df["charges"] > 0) & (df["children"] >= 0))
    return df.loc[valid_data]


# percentage of claims that exceed $50,000
def percent_high_claims(df: pd.DataFrame) -> float:
    high_claims = df["charges"] > 50000
    percentage = (high_claims.sum() / len(df)) * 100
    return round(percentage, 2)


def average_charges_by_region(df: pd.DataFrame) -> pd.Series:
    mean_charges_by_region = df.groupby("region")["charges"].mean().round(2)
    return mean_charges_by_region


def percent_smokers_by_region(df: pd.DataFrame) -> pd.Series:
    percent_smoker_by_region = df.groupby("region")["smoker"].mean().mul(100).round(2)
    return percent_smoker_by_region


def charges_ranked_by_region(df: pd.DataFrame) -> list[str]:
    mean_charges_by_region = (df.groupby("region")["charges"].mean().sort_values(ascending=False))
    return mean_charges_by_region.index.tolist()


def ols_coefficient_bmi_and_charges(df: pd.DataFrame) -> float:
    ols_model = LinearRegression()
    ols_model.fit(df[["bmi"]], df["charges"])
    ols_coefficient = ols_model.coef_[0]
    return round(ols_coefficient, 2)


def gamma_regression_coefficient_bmi_and_charges(df: pd.DataFrame) -> float:
    gamma_model = GammaRegressor()
    gamma_model.fit(df[["bmi"]], df["charges"])
    gamma_coefficient = float(gamma_model.coef_[0])
    return gamma_coefficient


def main() -> None:
    df = load_data(CSV_FILE)
    df = convert_smoker_to_boolean(df)
    df = remove_illogical_data(df)

    percentage = percent_high_claims(df)
    ols_coefficient = ols_coefficient_bmi_and_charges(df)
    gamma_coefficient = gamma_regression_coefficient_bmi_and_charges(df)
    gamma_percent_change = math.expm1(gamma_coefficient) * 100
    mean_charges_by_region = average_charges_by_region(df)
    smoker_percentages_by_region = percent_smokers_by_region(df)
    ranked_regions = charges_ranked_by_region(df)
    highest_charge_region = mean_charges_by_region.idxmax()

    print(f"The percentage of claims greater than $50,000 is approximately {percentage}%")
    print(f"The LinearRegression BMI coefficient (OLS slope) is ${ols_coefficient} per BMI unit.")
    print(f"GammaRegressor estimates a {gamma_percent_change:.2f}% increase in expected charges per 1-point increase in BMI (BMI-only model).")

    region_summaries = [
        f"${mean_charges_by_region[region]:.2f} mean claim charges, and "
        f"{smoker_percentages_by_region[region]:.2f}% smokers for {region}"
        for region in mean_charges_by_region.index
    ]
    print("The average insurance claim charges and percent smokers by region are: " + ", ".join(region_summaries) + ".")
    print("The four regions ranked from highest to lowest average charge are: " + ", ".join(ranked_regions) + ".")
    print(f"The region with the highest average charge is {highest_charge_region}.")


if __name__ == "__main__":
    main()
