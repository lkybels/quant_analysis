# -*- coding: utf-8 -*-
"""
Created on Thu Dec 18 05:43:43 2025

@author: leyla


"""

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


CSV_FILE = "Nat_Gas.csv"
TARGET_DATE = "2025-06-15"


def read_csv(filename):
    """
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Reads csv file. Separates dates and prices for plotting.
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    INPUTS:
        filename: float
                datafile containing existing data
    RETURNS:
        dates, prices: list
                    lists containing dates and prices from csv file.
    """
    df = pd.read_csv(filename)
    df["Dates"] = pd.to_datetime(df["Dates"],
                                 format="%m/%d/%y")
    dates = df["Dates"].tolist()
    prices = df["Prices"].tolist()
    return dates, prices


def predict_trend(dates, prices):
    """
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Predicts the next 12 months of data based on the existing data.
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    INPUTS:
        dates, prices: list
                    Existing data
    RETURNS:
        forecast: DataFrame
                Predicted data
    """
    model = ExponentialSmoothing(prices, trend='add', seasonal='add',
                                 seasonal_periods=12)
    fit = model.fit()

    forecast_values = fit.forecast(12)
    last_date = pd.to_datetime(dates[-1])

    future_dates = pd.date_range(start=last_date + pd.offsets.MonthBegin(1),
                                 periods=12,
                                 freq='M')
    forecast = pd.DataFrame({'Date': future_dates, 'Price': forecast_values})
    return forecast


def plot_data(X, Y, forecast):
    """
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Plots the existing and predicted data.
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    """
    x, y = forecast.iloc[:, 0], forecast.iloc[:, 1]
    plt.plot(X, Y, label='Historical')
    plt.plot(x, y, '--', label='Forecast')
    plt.title("Natural Gas Prices")
    plt.xlabel("Date")
    plt.xticks(rotation=45, fontsize=8)
    plt.ylabel("Price / £ ")
    plt.legend()
    plt.show()


def extract_data(forecast):
    """
    Prints the price of natural gas in the month of TARGET_DATE
    """
    target_date = pd.Timestamp(TARGET_DATE)

    idx = (forecast['Date'] - target_date).abs().idxmin()

    nearest_date = forecast.loc[idx, 'Date']
    price = forecast.loc[idx, 'Price']

    return print(f"{nearest_date} : £{price:.2f}")


def main():
    """
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                        MAIN FUNCTION
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    """
    dates, prices = read_csv(CSV_FILE)
    forecast = predict_trend(dates, prices)
    plot_data(dates, prices, forecast)
    extract_data(forecast)


if __name__ == "__main__":
    main()
