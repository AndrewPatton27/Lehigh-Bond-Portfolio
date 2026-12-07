"""Print the full daily close history of ZN=F (10-year Treasury note futures) from Yahoo Finance.

Downloads period="max" (every trading day Yahoo has for the continuous contract). Needs network access.
"""

import yfinance as yf

def main():
    """Download the ZN=F history and print its Close column."""
    ticker = "ZN=F"
    data = yf.download(ticker, period="max", progress=False)
    print(data["Close"][ticker])

if __name__ == '__main__':
    main()