# Customer Segmentation and Association Mining Dashboard

## Included files
- `app.py` — interactive Streamlit dashboard
- `data/retail_transactions.csv` — ready-to-use synthetic retail transaction dataset
- `requirements.txt` — required Python packages

## Run in VS Code (Windows)
1. Extract the ZIP file.
2. Open the extracted `customer_segmentation_dashboard` folder in VS Code.
3. Open Terminal → New Terminal.
4. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   ```
5. Activate it:
   ```bash
   .\venv\Scripts\activate
   ```
6. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
7. Start the dashboard:
   ```bash
   streamlit run app.py
   ```
8. The dashboard opens in your browser. If it does not, open the Local URL shown in the terminal (usually http://localhost:8501).

## Dashboard features
- K-Means customer segmentation (default K=3; adjustable from 3 to 6)
- Customer cluster scatter plot using PCA for 2D visualization
- Segment profile charts and summary table
- Apriori itemsets and association rules (default support 0.01 and confidence 0.50)
- Business recommendations and dataset preview
- Optional CSV uploader

## CSV format
The uploaded CSV should contain these columns:
`TransactionID`, `CustomerID`, `Product`, `Quantity`, `UnitPrice`

The included dataset is synthetic and intended for assignment/demo use. For real business decisions, use an authorized real dataset and validate the findings.
