# NexGen Logistics - Delivery Pain Index Dashboard

## Overview

This project analyzes operational bottlenecks in NexGen's logistics network by combining delivery delays, cost data, and customer feedback into a composite "Pain Index" metric. The interactive dashboard enables management to quickly identify problematic routes and optimize resource allocation.

## Problem Statement

NexGen Logistics lacks visibility into where operational issues are concentrated across their delivery network. Without a unified view of delays, costs, and customer complaints, it's difficult to prioritize improvement efforts effectively.

## Solution

The Delivery Pain Index Dashboard aggregates multiple pain signals into a single metric:

```
Pain Index = α × (Delay Rate) + β × (Normalized Cost) + γ × (Bad Feedback Rate)
```

Where weights (α, β, γ) can be adjusted based on business priorities.

## Installation

### Requirements
- Python 3.8 or higher

### Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Verify data files are present:
- orders.csv
- delivery_performance.csv
- cost_breakdown.csv
- customer_feedback.csv
- routes_distance.csv
- warehouse_inventory.csv
- vehicle_fleet.csv

## Usage

Run the dashboard:

```bash
streamlit run streamlit_app.py
```

The application will open in your browser at `http://localhost:8501`

### Dashboard Features

**Sidebar Controls:**
- Date range filter
- Pain weight adjustments (delay, cost, complaints)
- Grouping options (route, origin, destination)
- Carrier and priority filters

**Visualizations:**
1. Geographic heatmap of pain scores
2. Time series trend analysis
3. Cost breakdown charts
4. Customer feedback analysis
5. Delivery status distribution
6. **Predictive analytics - ML-based route performance forecasting**

**Data Export:**
- Download pain analysis results (CSV)
- Export filtered order data (CSV)

## Technical Details

### Data Processing

The application loads 7 CSV files and performs the following:

1. Data Integration - Left joins on Order_ID to preserve all orders
2. Feature Engineering - Creates derived metrics (delay flags, total costs, rating categories)
3. Aggregation - Groups data by route/origin/destination
4. Pain Calculation - Applies weighted formula to generate pain scores

### Pain Index Methodology

**Components:**
- Delay Rate: Percentage of late deliveries
- Cost Factor: Normalized average total cost (0-1 scale)
- Complaint Rate: Percentage of orders with rating ≤ 3

**Severity Levels:**
- 0-25: Low
- 25-50: Medium
- 50-75: High
- 75-100: Critical

### Technology Stack

- Backend: Python (pandas, numpy)
- Frontend: Streamlit
- Visualization: Plotly
- Caching: Streamlit cache decorators for performance

## Project Structure

```
code/
├── streamlit_app.py          # Main dashboard application
├── app.ipynb                  # Data exploration notebook
├── requirements.txt           # Python dependencies
├── README.md                  # Documentation
│
├── orders.csv                 # Order data
├── delivery_performance.csv   # Delivery metrics
├── cost_breakdown.csv         # Cost components
├── customer_feedback.csv      # Customer reviews
├── routes_distance.csv        # Route information
├── warehouse_inventory.csv    # Inventory data
└── vehicle_fleet.csv          # Fleet information
```

## Analysis Capabilities

### Route-Level Analysis
- Identify worst-performing corridors
- Compare costs across routes
- Analyze delay patterns by route

### Temporal Analysis
- Track pain trends over time
- Identify seasonal patterns
- Monitor improvement progress

### Cost Analysis
- Break down cost components (fuel, labor, maintenance, etc.)
- Identify optimization opportunities
- Compare cost efficiency across routes

### Customer Feedback
- Categorize complaints by issue type
- Correlate ratings with operational metrics
- Identify customer satisfaction drivers

## Author

Praketh  
October 2025
