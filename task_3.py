# -*- coding: utf-8 -*-
"""
Created on Tue Jun 16 21:18:52 2026

@author: leyla
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression


CSV_FILE = "Task 3 and 4_Loan_Data.csv"


OUTSTANDING_CREDIT_LINES = 2
LOAN_AMT_OUTSTANDING = 5000
TOTAL_DEBT = 6000
INCOME = 50000
YEARS_EMPLOYED = 7
FICO_SCORE = 800
LOAN_AMOUNT = 80000


def read_csv(filename):
    """
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                      Reads csv file.
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    INPUTS:
        filename: float
                datafile containing existing data
    RETURNS:

    """
    df = pd.read_csv(filename)

    return df


def train_function(df):
    """
    Uses an exponential fit to determine the coefficients of each attribute to
    use to determine the probability of default.
    """
    df["debt_to_income"] = df["total_debt_outstanding"] / df["income"]
    X_train = df.drop(columns=["default", "customer_id"])
    y_train = df["default"]
    model = LogisticRegression()
    model.fit(X_train, y_train)
    return model


def calculate_prob_of_default(model):

    X_new = pd.DataFrame({
        "credit_lines_outstanding": [OUTSTANDING_CREDIT_LINES],
        "loan_amt_outstanding": [LOAN_AMT_OUTSTANDING],
        "total_debt_outstanding": [TOTAL_DEBT],
        "income": [INCOME],
        "years_employed": [YEARS_EMPLOYED],
        "fico_score": [FICO_SCORE],
        "debt_to_income": [TOTAL_DEBT / INCOME]
        })

    PD = model.predict_proba(X_new)[0, 1]

    return PD


def calculate_expected_loss(df, PD):

    E = LOAN_AMT_OUTSTANDING  # exposure
    recovery_rate = 0.1
    LGD = 1 - recovery_rate    # loss_given_default

    loss = PD * LGD * E
    return loss


def main():
    """
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                        MAIN FUNCTION
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    """
    df = read_csv(CSV_FILE)
    model = train_function(df)
    PD = calculate_prob_of_default(model) * 100
    loss = calculate_expected_loss(df, PD)
    print(f"probability of default: {PD:.4g}%")
    print(f"expected loss: £{loss:.2f}")


if __name__ == "__main__":
    main()
