"""
Monte Carlo simulation for stock portfolio analysis.

This module provides functionality to retrieve stock data and calculate
portfolio statistics for Monte Carlo simulations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime as dt
import yfinance as yf
from typing import List, Tuple


# Constants
LOOKBACK_DAYS = 365
DEFAULT_STOCKS = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']


def get_stock_data(stocks: List[str], start: dt.date, end: dt.date) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Retrieve stock data and calculate returns statistics.
    
    Args:
        stocks: List of stock symbols
        start: Start date for data retrieval
        end: End date for data retrieval
        
    Returns:
        Tuple of (mean_returns, covariance_matrix)
        
    Raises:
        ValueError: If no data is retrieved for the given stocks
    """
    try:
        # Download stock data using yfinance
        stock_data = yf.download(stocks, start=start, end=end, progress=False)
        
        if stock_data.empty:
            raise ValueError(f"No data retrieved for stocks: {stocks}")
            
        # Extract closing prices
        close_prices = stock_data['Close']
            
        # Calculate returns
        returns = close_prices.pct_change().dropna()
        
        if returns.empty:
            raise ValueError("No returns data available after processing")
            
        mean_returns = returns.mean()
        cov_matrix = returns.cov()
        
        return mean_returns, cov_matrix
        
    except Exception as e:
        print(f"Error retrieving stock data: {e}")
        raise


def main():
    """Main execution function."""
    try:
        # Set up date range
        end_date = dt.datetime.now().date()
        start_date = end_date - dt.timedelta(days=LOOKBACK_DAYS)
        
        # Get stock data
        print(f"Retrieving data for {DEFAULT_STOCKS} from {start_date} to {end_date}")
        mean_returns, cov_matrix = get_stock_data(DEFAULT_STOCKS, start_date, end_date)

        weights = np.random.random(len(DEFAULT_STOCKS))
        weights /= np.sum(weights)

        mc_simulations = 10000

        time_frame = 100 # days

        meanMetrics = np.full(shape=(time_frame, len(DEFAULT_STOCKS)), fill_value=0.0)
        meanMetricsTransposed = meanMetrics.T
        
        portofolio_sims = np.full(shape=(time_frame, mc_simulations), fill_value=0.0)
        
        initial_portfolio_value = 10000
        
        

        for m in range (0, mc_simulations):
            #MC Simulation
            Z = np.random.normal(size=(time_frame, len(weights)))
            L = np.linalg.cholesky(cov_matrix)
            dailyReturns = meanMetricsTransposed + np.inner(L, Z)
            portofolio_sims[:, m] = np.cumprod(np.inner(weights, dailyReturns.T) + 1) * initial_portfolio_value
       
       
        plt.figure(figsize=(10, 6))
        plt.plot(portofolio_sims)
        plt.title('Monte Carlo Simulation of Portfolio Value Over Time')
        plt.xlabel('Days')
        plt.ylabel('Portfolio Value')
        plt.grid(True)
        plt.show()
        
    except Exception as e:
        print(f"Error in main execution: {e}")


if __name__ == "__main__":
    main()