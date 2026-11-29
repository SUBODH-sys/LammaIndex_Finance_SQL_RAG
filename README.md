# 📈 LlamaIndex Finance SQL RAG

Talk to your tables in plain English: **Question ➜ SQL ➜ Answer** (plus charts on request).

Built with **LlamaIndex**, **Groq**, **SQLite**, **Plotly** and **Streamlit**.

## 🚀 Live Demo

👉 [lammaindexsql.streamlit.app](https://lammaindexsql.streamlit.app/)

## 🔄 How it works

1. You ask a question, e.g. *"Which 5 companies had the highest net profit margin in 2025?"*
2. An LLM turns it into a SQL query using the table schema and a small data dictionary.
3. The query runs on a **read-only** SQLite database.
4. You get a short written answer, the SQL, the result table and an optional Plotly chart.

🗺️ See the [process flowchart](flowchart.png) for the full picture.

## ✨ Features

- Text-to-SQL with LlamaIndex `NLSQLTableQueryEngine`
- Read-only database, so generated SQL can never change your data
- Charts on demand (line, bar, pie, scatter and more)
- Follow-up questions ("now do the same for Nvidia")
- LLM response caching to save Groq rate-limit quota

## 📦 Dataset

[47 Companies. 10 Sectors. 5 Years of Data.](https://www.kaggle.com/datasets/sometimessubodh/bcgx-updated-2021-2025)

| Table | CSV | Contents |
|---|---|---|
| `financials` | `Financials_with_Valuation.csv` | Revenue, net income, assets, margins, P/E, P/S, P/B… |
| `stock_market` | `Stock_Market_Data.csv` | Close/high/low, returns, volatility, volume… |

## 📓 Kaggle Notebook

[🦙 LammaIndex Stock & Finance SQL RAG](https://www.kaggle.com/code/sometimessubodh/lammaindex-stock-finance-sql-rag)

A short, step-by-step walkthrough you can fork and run.

## 💻 Run locally

```bash
git clone https://github.com/SUBODH-sys/LammaIndex_Finance_SQL_RAG.git
cd LammaIndex_Finance_SQL_RAG
pip install -r requirements.txt

export GROQ_API_KEY="your_key_here"   # free key: https://console.groq.com/keys
streamlit run main.py
```

Download the two CSVs from the dataset above and place them next to `main.py` (or set `DATA_DIR`).

## 🙌 Support

If you like this project, please ⭐ the repo and upvote the Kaggle notebook!
