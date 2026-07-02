# -*- coding: utf-8 -*-
"""
Created on Wed Jun 10 16:42:56 2026

@author: leyla
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


CSV_FILE = "Nat_Gas.csv"

INJECTION_DATES = ["2025-06-15", "2025-07-15"]
AMOUNT_INJECTED = [1e6, 2e6]
WITHDRAWAL_DATES = ["2026-02-15", "2026-07-15"]
AMOUNT_WITHDRAWN = [5e5, 2.5e6]

STORAGE_FEE = 1e5      # fee per million
INOUT_COST = 1e4       # fee per million
TRANSPORT_COST = 5e4   # fee per million
MAXIMUM_CAPACITY = 1e8


# TARGET_DATES = "2025-06-15"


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
    plot_forecast = pd.DataFrame({'Date': future_dates, 'Price':
                                  forecast_values})
    return plot_forecast


def fit_model(prices):
    model = ExponentialSmoothing(
        prices,
        trend='add',
        seasonal='add',
        seasonal_periods=12
    )

    return model.fit()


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


def extract_data(chosen_dates, forecast):
    """
    Prints the price of natural gas in the month of TARGET_DATE
    """
    dates = []
    prices = []
    for d in chosen_dates:
        target_date = pd.Timestamp(d)
        idx = (forecast['Date'] - target_date).abs().idxmin()
        nearest_date = forecast.loc[idx, 'Date']
        price = forecast.loc[idx, 'Price']
        dates.append(nearest_date.strftime("%Y-%m-%d"))
        prices.append(price)
    return dates, prices


def predict_prices(target_dates, dates, fit):
    """
    Predict prices for a list of future dates.

    Parameters
    ----------
    target_dates : list
        List of dates as strings or Timestamps.
    dates : list
        Historical dates.
    fit : HoltWintersResults
        Fitted ExponentialSmoothing model.

    Returns
    -------
    pred_dates : list
        Dates used for prediction.
    pred_prices : list
        Predicted prices.
    """

    last_date = pd.Timestamp(dates[-1])

    pred_dates = []
    pred_prices = []

    for target_date in target_dates:
        target_date = pd.Timestamp(target_date)

        months_ahead = (
            (target_date.year - last_date.year) * 12 +
            (target_date.month - last_date.month)
        )

        if months_ahead <= 0:
            raise ValueError(
                f"{target_date.strftime('%Y-%m-%d')} "
                "is not after the last historical date"
            )

        forecast = fit.forecast(months_ahead)

        pred_dates.append(target_date.strftime("%Y-%m-%d"))
        pred_prices.append(float(np.asarray(forecast)[-1]))

    return pred_dates, pred_prices


def value_contract(injection_dates,
                   injection_prices,
                   injection_amounts,
                   withdrawal_dates,
                   withdrawal_prices,
                   withdrawal_amounts):
    """
    Simulate storage inventory through time.

    Returns
    -------
    results : dict
        contract_cost : Cost of storage service only
        trading_profit : Profit from gas price movements
        net_value : trading_profit - contract_cost
    """

    events = []

    for d, p, v in zip(injection_dates,
                       injection_prices,
                       injection_amounts):

        events.append({
            "date": pd.Timestamp(d),
            "type": "inject",
            "price": p,
            "volume": v
        })

    for d, p, v in zip(withdrawal_dates,
                       withdrawal_prices,
                       withdrawal_amounts):

        events.append({
            "date": pd.Timestamp(d),
            "type": "withdraw",
            "price": p,
            "volume": v
        })

    events.sort(key=lambda x: x["date"])

    inventory = 0

    storage_cost = 0
    injection_cost = 0
    withdrawal_cost = 0

    gas_purchase_cost = 0
    gas_sale_revenue = 0

    previous_date = events[0]["date"]

    for event in events:

        current_date = event["date"]

        days_stored = (current_date - previous_date).days

        # charge storage fees on inventory currently held
        storage_cost += (
            inventory / 1e6
        ) * STORAGE_FEE * (days_stored / 30)

        volume = event["volume"]

        if event["type"] == "inject":

            if inventory + volume > MAXIMUM_CAPACITY:
                raise ValueError(
                    f"Storage capacity exceeded on "
                    f"{current_date.date()}"
                )

            inventory += volume

            # storage operator charges
            injection_cost += (
                volume / 1e6
            ) * (INOUT_COST + TRANSPORT_COST)

            # customer gas purchase
            gas_purchase_cost += (
                volume * event["price"]
            )

        else:

            if volume > inventory:
                raise ValueError(
                    f"Insufficient inventory on "
                    f"{current_date.date()}"
                )

            inventory -= volume

            # storage operator charges
            withdrawal_cost += (
                volume / 1e6
            ) * (INOUT_COST + TRANSPORT_COST)

            # customer gas sale
            gas_sale_revenue += (
                volume * event["price"]
            )

        previous_date = current_date

    # What the storage company charges
    contract_cost = (
        storage_cost
        + injection_cost
        + withdrawal_cost
    )

    # What the customer makes from trading gas
    trading_profit = (
        gas_sale_revenue
        - gas_purchase_cost
    )

    # Customer's overall value after paying storage fees
    net_value = (
        trading_profit
        - contract_cost
    )

    return contract_cost, trading_profit, net_value


def main():
    """
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                        MAIN FUNCTION
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    """
    dates, prices = read_csv(CSV_FILE)
    plot_forecast = predict_trend(dates, prices)
    fit = fit_model(prices)
    plot_data(dates, prices, plot_forecast)
    inject_dates, inject_prices = predict_prices(INJECTION_DATES, dates, fit)
    withdraw_dates, withdraw_prices = predict_prices(WITHDRAWAL_DATES,
                                                     dates, fit)
    if sum(AMOUNT_WITHDRAWN) > sum(AMOUNT_INJECTED):
        raise ValueError(
            "Cannot withdraw more gas than injected."
        )

    (contract_cost,
     trading_profit,
     net_value) = value_contract(inject_dates, inject_prices,
                                 AMOUNT_INJECTED,
                                 withdraw_dates, withdraw_prices,
                                 AMOUNT_WITHDRAWN)
    print(f"Contract cost = £{contract_cost:,.2f}")
    print(f"Trading profit = £{trading_profit:,.2f}")
    print(f"Net Value = £{net_value:,.2f}")


if __name__ == "__main__":
    main()
