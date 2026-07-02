# -*- coding: utf-8 -*-
"""
Created on Wed Jun 24 13:46:37 2026

@author: leyla


I have split the fico scores into two sections, handling the two sections
separately. The first 300-600, and the second 600-850.

The code processes the upper and lower individually, combining them together
at the end in the main function.


"""


import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


CSV_FILE = "Task 3 and 4_Loan_Data.csv"


def read_csv(filename):
    """
    Reads csv file.
    """
    df = pd.read_csv(filename)
    return df


def segment_ll(j, i, N, K):
    """
    ll stands for log likelihood

    I have used laplace smoothing to deal with the cases where p=0 or p=1. This
    is because ln(0) and ln(1) are undefined, so using laplace smoothing
    ensures this case is avoided. I have used it across all points for
    consistency.

    The first if statement neatly handles the case where p is undefined (when
    it requires division by 0).

    This function calculates the log likelihood of a 'segment' of data.
    """
    n = N[i] - N[j]   # total observations in segment
    k = K[i] - K[j]   # total defaults in segment

    if n == 0:
        return 0
    p = (k + 1) / (n + 2)  # Laplace smoothing
    return k * np.log(p) + (n - k) * np.log(1 - p)


def prebin(df, n_bins):
    """
    This function 'bins' the data in order to speed up the processing of large
    data sets. I found that when running my code, it could take minutes-
    hours to run due to the size of the file. Binning the data allowed for it
    to be processed much more efficiently.
    """
    df["prebin"] = pd.qcut(df["fico_score"], q=n_bins, duplicates="drop")

    grouped = df.groupby("prebin").agg(n=("default", "count"),
                                       k=("default", "sum"),
                                       fico_mean=("fico_score", "mean")
                                       ).reset_index()
    return grouped


def optimal_buckets_loglik(grouped, K_buckets):
    """
    Using the groups formed by binning the data, this function determined the
    bucket boundary values by maximising the log likelihood of the data.
    """
    n_bins = len(grouped)

    N = np.concatenate(([0], np.cumsum(grouped["n"].values)))
    K = np.concatenate(([0], np.cumsum(grouped["k"].values)))

    dp = np.full((n_bins+1, K_buckets+1), -np.inf)
    prev = np.zeros((n_bins+1, K_buckets+1), dtype=int)

    dp[0][0] = 0
    for k in range(1, K_buckets+1):
        for i in range(1, n_bins+1):
            for j in range(i):
                val = dp[j][k-1] + segment_ll(j, i, N, K)
                if val > dp[i][k]:
                    dp[i][k] = val
                    prev[i][k] = j
    boundaries_idx = []
    i, k = n_bins, K_buckets
    while k > 0:
        j = prev[i][k]
        boundaries_idx.append((j, i))
        i = j
        k -= 1
    boundaries_idx.reverse()
    return boundaries_idx, dp[n_bins][K_buckets]


def extract_boundaries(grouped, boundaries_idx):
    """
    Uses the boundary indexes to determine the boundaries, using the fact that
    minimum and maximum fico scores are 300 and 850, respectively.
    """
    fico_vals = grouped["fico_mean"].values
    boundaries = [300]
    for (j, i) in boundaries_idx[:-1]:
        boundaries.append(fico_vals[i-1])
    boundaries.append(850)
    return boundaries


def assign_ratings(df, boundaries):
    """
    Assigns each bucket a rating in reverse order, i.e. highest credit score
    gets lowest rating (so rating is a risk rating).
    """
    bins = np.array(boundaries)
    ratings = np.digitize(df["fico_score"], bins) - 1

    # reverse scale
    ratings = len(boundaries) - 1 - ratings + 1

    df["rating"] = ratings
    return df


def main():
    """
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                        MAIN FUNCTION
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    """
    df = read_csv(CSV_FILE)
#             ~~~~~~~~~~ lower end data ~~~~~~~~~~~~~~~
    df_low = df[df["fico_score"] <= 600].copy()
    grouped_low = prebin(df_low, n_bins=300)
    bound_idx_low, ll_low = optimal_buckets_loglik(grouped_low, K_buckets=5)
    boundaries_low = extract_boundaries(grouped_low, bound_idx_low)
    boundaries_low[-1] = 600
#             ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

#             ~~~~~~~~~~ lower end data ~~~~~~~~~~~~~~~
    df_high = df[df["fico_score"] > 600].copy()
    grouped_high = prebin(df_high, n_bins=250)
    bound_idx_high, ll_high = optimal_buckets_loglik(grouped_high, K_buckets=5)
    boundaries_high = extract_boundaries(grouped_high, bound_idx_high)
    boundaries_high[0] = 600
#             ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    final_boundaries = boundaries_low[:-1] + boundaries_high
    ratings = assign_ratings(df, final_boundaries)

if __name__ == "__main__":
    main()
