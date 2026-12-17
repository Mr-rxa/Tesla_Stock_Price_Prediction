# Tesla Stock Price Prediction (SimpleRNN and LSTM)

Rahul Sharma, B.Tech IT

Predicts Tesla's closing price 1, 5 and 10 trading days ahead, and compares the two networks with simple baselines.

## Result
Mean absolute error on the test set (March 2018 to January 2020):

| Model | 1 day | 5 days | 10 days |
|---|---|---|---|
| Persistence (price will not change) | $7.26 | $17.64 | $27.87 |
| SimpleRNN | $7.30 | $17.54 | $27.98 |
| LSTM | $7.28 | $17.48 | $28.09 |

Neither network beats persistence by a margin that can be told apart from chance. The 90% price ranges held 85 to 89% of test values.

## Run it
Python 3.12. Internet is needed only to install the packages.

```
pip install -r requirements.txt
streamlit run app.py
```

For the notebook, open `Tesla_Stock_Price_Prediction.ipynb` in VS Code or Jupyter and choose Run All from this folder. It takes about 4 minutes on one CPU core.

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository.
2. At share.streamlit.io choose **Create app**, then select the repository and `app.py`.
3. Under Advanced settings choose Python 3.12, then Deploy.

## Files
| Path | Contents |
|---|---|
| `Tesla_Stock_Price_Prediction.ipynb` | Full analysis with saved outputs |
| `app.py` | Streamlit app |
| `src/data.py`, `src/models.py` | Reusable data and model code |
| `data/TSLA.csv` | Dataset |
| `models/` | Saved SimpleRNN and LSTM, plus scaling values |
| `results/` | Metrics, grid search tables and figures |
| `report/Tesla_Project_Report.pdf` | Project report |
| `demo/` | App screenshot and captioned demo video (no audio) |

## Data
`TSLA.csv`, daily prices from 29 June 2010 to 3 February 2020, from the [link given in the project brief](https://drive.google.com/file/d/1BHzdUi6-iKz7a3tnZunxcp_Td-7I24C7/view). The brief states no licence; it is included for coursework only.

## Limits
Price and volume history only, no news text. Prices are from before the 2020 and 2022 stock splits. Not investment advice.
