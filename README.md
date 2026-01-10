# Human-Centric Route Analytics Dashboard

This repository contains an interactive analytics dashboard developed to support an MSc Data Science dissertation on **human routing behaviour in last-mile delivery**.  
The dashboard is intended as an **exploratory and interpretative tool**, not a production system.

The analysis is based on the **Amazon Last Mile Routing Research Challenge (ALMRRC) 2021 dataset**.

---


## Requirements

- Python **3.10+**
- Virtual environment recommended

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

---

## Running the Dashboard

From the project root:

```bash
streamlit run dashboard.py
```

The application will open at:

```
http://localhost:8501
```

---

## Dashboard Pages

- **Overview**  
  High-level summary of routes, cities, and route quality distributions.

- **Explorer**  
  Feature-level inspection across route quality classes and cities.

- **Behaviour Insights**  
  Analysis of sequencing behaviour and routing complexity.

- **Model**  
  Inspection of the trained model, feature groups, confusion matrices, and threshold-based screening.

- **Score New Data**  
  Upload new data in the v2 feature format and obtain predicted route quality labels.  
  A sample input CSV is provided.

---

