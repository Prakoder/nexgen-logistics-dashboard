"""
NexGen Logistics - Delivery Pain Index Dashboard
Analysis tool for identifying operational bottlenecks in the delivery network.

Author: Praketh
Date: October 2025
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="NexGen Logistics - Pain Index Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Data Loading and Preprocessing

@st.cache_data
def load_data():
    """
    Load all 7 CSV files and perform initial data quality checks.
    Returns a dictionary of dataframes.
    """
    try:
        data = {
            'orders': pd.read_csv('orders.csv'),
            'delivery': pd.read_csv('delivery_performance.csv'),
            'costs': pd.read_csv('cost_breakdown.csv'),
            'feedback': pd.read_csv('customer_feedback.csv'),
            'routes': pd.read_csv('routes_distance.csv'),
            'warehouse': pd.read_csv('warehouse_inventory.csv'),
            'vehicle': pd.read_csv('vehicle_fleet.csv')
        }
        return data
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        st.stop()


@st.cache_data
def preprocess_data(data):
    """
    Merge datasets and engineer features for pain index calculation.
    Handles missing values and creates derived metrics.
    """
    # Merge all relevant datasets on Order_ID
    master = (data['orders']
              .merge(data['delivery'], on='Order_ID', how='left')
              .merge(data['costs'], on='Order_ID', how='left')
              .merge(data['routes'], on='Order_ID', how='left')
              .merge(data['feedback'], on='Order_ID', how='left'))
    
    # Convert Order_Date to datetime
    master['Order_Date'] = pd.to_datetime(master['Order_Date'])
    
    # Focus on orders with delivery records (core of pain analysis)
    master_with_delivery = master[master['Carrier'].notna()].copy()
    
    # ========== FEATURE ENGINEERING ==========
    
    # 1. Delay Metrics
    master_with_delivery['Is_Late'] = (
        master_with_delivery['Actual_Delivery_Days'] > 
        master_with_delivery['Promised_Delivery_Days']
    ).astype(int)
    
    master_with_delivery['Days_Late'] = (
        master_with_delivery['Actual_Delivery_Days'] - 
        master_with_delivery['Promised_Delivery_Days']
    ).clip(lower=0)
    
    # 2. Cost Metrics
    cost_components = ['Fuel_Cost', 'Labor_Cost', 'Vehicle_Maintenance', 
                       'Insurance', 'Packaging_Cost', 'Technology_Platform_Fee', 
                       'Other_Overhead']
    master_with_delivery['Total_Cost'] = master_with_delivery[cost_components].sum(axis=1)
    
    # Calculate cost efficiency (cost per km)
    master_with_delivery['Cost_Per_KM'] = (
        master_with_delivery['Total_Cost'] / 
        master_with_delivery['Distance_KM'].replace(0, np.nan)
    )
    
    # 3. Customer Satisfaction Metrics
    master_with_delivery['Bad_Rating'] = (
        master_with_delivery['Customer_Rating'] <= 3
    ).astype(int)
    
    # Use Rating from feedback table if available, otherwise use Customer_Rating
    # Check if 'Rating' column exists from feedback merge (might be suffixed)
    if 'Rating_y' in master_with_delivery.columns:
        master_with_delivery['Final_Rating'] = master_with_delivery['Rating_y'].fillna(
            master_with_delivery['Customer_Rating']
        )
    elif 'Rating' in master_with_delivery.columns:
        master_with_delivery['Final_Rating'] = master_with_delivery['Rating'].fillna(
            master_with_delivery['Customer_Rating']
        )
    else:
        # If no feedback rating available, just use Customer_Rating
        master_with_delivery['Final_Rating'] = master_with_delivery['Customer_Rating']
    
    # 4. Quality and Service Metrics
    master_with_delivery['Has_Quality_Issue'] = (
        master_with_delivery['Quality_Issue'] != 'Perfect'
    ).astype(int)
    
    # 5. Time-based features
    master_with_delivery['Year'] = master_with_delivery['Order_Date'].dt.year
    master_with_delivery['Month'] = master_with_delivery['Order_Date'].dt.month
    master_with_delivery['Week'] = master_with_delivery['Order_Date'].dt.isocalendar().week
    master_with_delivery['Day_of_Week'] = master_with_delivery['Order_Date'].dt.dayofweek
    
    # 6. Create route identifier
    master_with_delivery['Route_ID'] = (
        master_with_delivery['Origin'] + ' → ' + master_with_delivery['Destination']
    )
    
    return master_with_delivery


def calculate_pain_index(df, alpha=1.0, beta=1.0, gamma=1.0, group_by='Route_ID'):
    """
    Calculate Pain Index aggregated by specified grouping (route, origin, destination, etc.)
    
    Pain Index Formula:
    Pain = α * (late_pct) + β * (normalized_cost) + γ * (bad_rating_pct)
    
    Parameters:
    - alpha: Weight for delay component
    - beta: Weight for cost component  
    - gamma: Weight for customer complaint component
    - group_by: Column to group by (Route_ID, Origin, Destination, etc.)
    """
    # Determine grouping columns
    if group_by == 'Route_ID':
        group_cols = ['Route_ID', 'Origin', 'Destination']
    elif group_by == 'Origin':
        group_cols = ['Origin']
    elif group_by == 'Destination':
        group_cols = ['Destination']
    else:
        group_cols = [group_by]
    
    # Aggregate metrics by group
    pain_df = df.groupby(group_cols).agg(
        num_orders=('Order_ID', 'count'),
        avg_days_late=('Days_Late', 'mean'),
        late_pct=('Is_Late', 'mean'),
        avg_total_cost=('Total_Cost', 'mean'),
        avg_cost_per_km=('Cost_Per_KM', 'mean'),
        bad_rating_pct=('Bad_Rating', 'mean'),
        avg_rating=('Final_Rating', 'mean'),
        quality_issue_pct=('Has_Quality_Issue', 'mean'),
        avg_traffic_delay=('Traffic_Delay_Minutes', 'mean'),
        total_order_value=('Order_Value_INR', 'sum'),
        avg_distance=('Distance_KM', 'mean')
    ).reset_index()
    
    # Calculate normalized components (0-1 scale)
    # Avoid division by zero
    max_cost = pain_df['avg_total_cost'].max()
    if max_cost > 0:
        pain_df['cost_normalized'] = pain_df['avg_total_cost'] / max_cost
    else:
        pain_df['cost_normalized'] = 0
    
    # Calculate Pain Index
    pain_df['Pain_Index'] = (
        alpha * pain_df['late_pct'] +
        beta * pain_df['cost_normalized'] +
        gamma * pain_df['bad_rating_pct']
    )
    
    # Normalize Pain Index to 0-100 scale for easier interpretation
    max_pain = pain_df['Pain_Index'].max()
    if max_pain > 0:
        pain_df['Pain_Score'] = (pain_df['Pain_Index'] / max_pain) * 100
    else:
        pain_df['Pain_Score'] = 0
    
    # Classify pain severity
    pain_df['Pain_Level'] = pd.cut(
        pain_df['Pain_Score'],
        bins=[0, 25, 50, 75, 100],
        labels=['Low', 'Medium', 'High', 'Critical'],
        include_lowest=True
    )
    
    return pain_df.sort_values('Pain_Score', ascending=False)

# Visualization Functions

def create_pain_heatmap(pain_df):
    """
    Visualization #1: Interactive Heatmap of Pain Index by Origin-Destination
    Shows geographic pain hotspots across the network
    """
    # Pivot data for heatmap
    heatmap_data = pain_df.pivot_table(
        values='Pain_Score',
        index='Origin',
        columns='Destination',
        aggfunc='mean',
        fill_value=0
    )
    
    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data.values,
        x=heatmap_data.columns,
        y=heatmap_data.index,
        colorscale='RdYlGn_r',  # Red (high pain) to Green (low pain)
        text=np.round(heatmap_data.values, 1),
        texttemplate='%{text}',
        textfont={"size": 10},
        colorbar=dict(title="Pain Score"),
        hoverongaps=False
    ))
    
    fig.update_layout(
        title='Delivery Pain Index Heatmap by Route Corridor',
        xaxis_title='Destination City',
        yaxis_title='Origin City',
        height=500,
        font=dict(size=12)
    )
    
    return fig


def create_time_series(df, freq='W'):
    """
    Visualization #2: Time Series of Pain Index Over Time
    Shows trends and seasonal patterns in operational pain
    """
    # Create time-based aggregation
    df_copy = df.copy()
    
    if freq == 'D':
        df_copy['Time_Period'] = df_copy['Order_Date'].dt.date
        period_label = 'Daily'
    elif freq == 'W':
        df_copy['Time_Period'] = df_copy['Order_Date'].dt.to_period('W').dt.start_time
        period_label = 'Weekly'
    else:  # Monthly
        df_copy['Time_Period'] = df_copy['Order_Date'].dt.to_period('M').dt.start_time
        period_label = 'Monthly'
    
    # Aggregate by time period
    time_series = df_copy.groupby('Time_Period').agg(
        late_pct=('Is_Late', 'mean'),
        avg_cost=('Total_Cost', 'mean'),
        bad_rating_pct=('Bad_Rating', 'mean'),
        num_orders=('Order_ID', 'count')
    ).reset_index()
    
    # Calculate rolling pain index
    max_cost = time_series['avg_cost'].max()
    if max_cost > 0:
        time_series['Pain_Index'] = (
            time_series['late_pct'] +
            (time_series['avg_cost'] / max_cost) +
            time_series['bad_rating_pct']
        ) / 3 * 100  # Normalize to 0-100
    else:
        time_series['Pain_Index'] = 0
    
    # Create figure with secondary y-axis
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Add Pain Index line
    fig.add_trace(
        go.Scatter(
            x=time_series['Time_Period'],
            y=time_series['Pain_Index'],
            name='Pain Index',
            line=dict(color='red', width=3),
            mode='lines+markers'
        ),
        secondary_y=False
    )
    
    # Add order volume bars
    fig.add_trace(
        go.Bar(
            x=time_series['Time_Period'],
            y=time_series['num_orders'],
            name='Order Volume',
            marker_color='lightblue',
            opacity=0.6
        ),
        secondary_y=True
    )
    
    fig.update_xaxes(title_text="Time Period")
    fig.update_yaxes(title_text="Pain Index Score", secondary_y=False)
    fig.update_yaxes(title_text="Number of Orders", secondary_y=True)
    
    fig.update_layout(
        title=f'{period_label} Pain Index Trend with Order Volume',
        hovermode='x unified',
        height=400
    )
    
    return fig


def create_cost_breakdown(pain_df, top_n=10):
    """
    Visualization #3: Cost Breakdown for Top Pain Hotspots
    Identifies cost drivers in problematic routes
    """
    # Determine which column to use for labels based on what's available
    if 'Route_ID' in pain_df.columns:
        label_col = 'Route_ID'
        y_label = 'Route'
    elif 'Origin' in pain_df.columns:
        label_col = 'Origin'
        y_label = 'Origin City'
    elif 'Destination' in pain_df.columns:
        label_col = 'Destination'
        y_label = 'Destination City'
    else:
        label_col = pain_df.columns[0]
        y_label = 'Group'
    
    top_data = pain_df.nlargest(top_n, 'Pain_Score')
    
    fig = go.Figure()
    
    # Create stacked bar for top routes
    fig.add_trace(go.Bar(
        y=top_data[label_col],
        x=top_data['avg_total_cost'],
        orientation='h',
        marker=dict(
            color=top_data['Pain_Score'],
            colorscale='Reds',
            showscale=True,
            colorbar=dict(title="Pain Score")
        ),
        text=top_data['avg_total_cost'].round(2),
        textposition='auto',
        hovertemplate='<b>%{y}</b><br>Avg Cost: ₹%{x:.2f}<extra></extra>'
    ))
    
    fig.update_layout(
        title=f'Average Total Cost for Top {top_n} Pain Hotspots',
        xaxis_title='Average Total Cost (INR)',
        yaxis_title=y_label,
        height=500,
        showlegend=False
    )
    
    return fig


def create_detailed_cost_breakdown(df, route_id):
    """
    Detailed cost component breakdown for a specific route
    """
    route_data = df[df['Route_ID'] == route_id]
    
    cost_components = {
        'Fuel': route_data['Fuel_Cost'].mean(),
        'Labor': route_data['Labor_Cost'].mean(),
        'Maintenance': route_data['Vehicle_Maintenance'].mean(),
        'Insurance': route_data['Insurance'].mean(),
        'Packaging': route_data['Packaging_Cost'].mean(),
        'Platform Fee': route_data['Technology_Platform_Fee'].mean(),
        'Overhead': route_data['Other_Overhead'].mean()
    }
    
    fig = go.Figure(data=[go.Pie(
        labels=list(cost_components.keys()),
        values=list(cost_components.values()),
        hole=0.4,
        marker=dict(colors=px.colors.sequential.RdBu)
    )])
    
    fig.update_layout(
        title=f'Cost Breakdown for {route_id}',
        height=400
    )
    
    return fig


def create_feedback_analysis(df):
    """
    Visualization #4: Customer Feedback and Complaint Analysis
    Breaks down feedback by issue category and location
    """
    # Create two subplots
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Complaints by Issue Category', 'Average Rating by Origin City'),
        specs=[[{"type": "bar"}, {"type": "bar"}]]
    )
    
    # Chart 1: Issue Category Distribution
    if 'Issue_Category' in df.columns:
        issue_counts = df['Issue_Category'].value_counts()
        fig.add_trace(
            go.Bar(
                x=issue_counts.index,
                y=issue_counts.values,
                marker_color='indianred',
                name='Issues'
            ),
            row=1, col=1
        )
    
    # Chart 2: Average Rating by Origin
    rating_by_origin = df.groupby('Origin')['Final_Rating'].mean().sort_values()
    
    # Color code by rating
    colors = ['red' if x < 3 else 'orange' if x < 4 else 'green' 
              for x in rating_by_origin.values]
    
    fig.add_trace(
        go.Bar(
            x=rating_by_origin.values,
            y=rating_by_origin.index,
            orientation='h',
            marker_color=colors,
            name='Avg Rating'
        ),
        row=1, col=2
    )
    
    fig.update_xaxes(title_text="Number of Complaints", row=1, col=1)
    fig.update_xaxes(title_text="Average Rating", row=1, col=2)
    fig.update_yaxes(title_text="Issue Category", row=1, col=1)
    fig.update_yaxes(title_text="Origin City", row=1, col=2)
    
    fig.update_layout(
        height=400,
        showlegend=False,
        title_text="Customer Feedback Analysis"
    )
    
    return fig


def create_delivery_status_chart(df):
    """
    Additional Visualization: Delivery Status Distribution
    """
    status_counts = df['Delivery_Status'].value_counts()
    
    fig = go.Figure(data=[go.Pie(
        labels=status_counts.index,
        values=status_counts.values,
        marker=dict(colors=['green', 'yellow', 'orange', 'red'])
    )])
    
    fig.update_layout(
        title='Delivery Status Distribution',
        height=350
    )
    
    return fig


def build_predictive_model(df):
    """
    Build ML model to predict route pain scores based on historical patterns.
    Uses Random Forest to forecast which routes will have high pain next period.
    """
    # Prepare data for modeling
    model_df = df.copy()
    
    # Create time-based features
    model_df['week_of_year'] = model_df['Order_Date'].dt.isocalendar().week
    model_df['day_of_week'] = model_df['Order_Date'].dt.dayofweek
    model_df['month'] = model_df['Order_Date'].dt.month
    
    # Aggregate by route and week for time series
    weekly_route = model_df.groupby(['Route_ID', 'week_of_year']).agg({
        'Is_Late': 'mean',
        'Total_Cost': 'mean',
        'Bad_Rating': 'mean',
        'Distance_KM': 'mean',
        'Traffic_Delay_Minutes': 'mean',
        'Order_ID': 'count'
    }).reset_index()
    
    weekly_route.columns = ['Route_ID', 'week', 'delay_rate', 'avg_cost', 
                            'bad_rating_rate', 'distance', 'traffic_delay', 'order_count']
    
    # Calculate pain score for each route-week
    max_cost = weekly_route['avg_cost'].max()
    if max_cost > 0:
        weekly_route['pain_score'] = (
            weekly_route['delay_rate'] + 
            (weekly_route['avg_cost'] / max_cost) + 
            weekly_route['bad_rating_rate']
        ) / 3 * 100
    else:
        weekly_route['pain_score'] = 0
    
    # Create lagged features (previous week's metrics)
    weekly_route = weekly_route.sort_values(['Route_ID', 'week'])
    weekly_route['prev_pain'] = weekly_route.groupby('Route_ID')['pain_score'].shift(1)
    weekly_route['prev_delay'] = weekly_route.groupby('Route_ID')['delay_rate'].shift(1)
    weekly_route['prev_cost'] = weekly_route.groupby('Route_ID')['avg_cost'].shift(1)
    
    # Drop rows with missing lagged features
    weekly_route = weekly_route.dropna()
    
    if len(weekly_route) < 10:
        return None, None, "Insufficient data for prediction"
    
    # Prepare features and target
    feature_cols = ['prev_pain', 'prev_delay', 'prev_cost', 'distance', 
                    'traffic_delay', 'order_count', 'week']
    X = weekly_route[feature_cols]
    y = weekly_route['pain_score']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    metrics = {
        'mae': mae,
        'r2': r2,
        'feature_importance': dict(zip(feature_cols, model.feature_importances_))
    }
    
    return model, weekly_route, metrics


def predict_next_period_pain(model, df, current_pain_df):
    """
    Predict pain scores for next period based on current data.
    """
    if model is None:
        return None
    
    # Get latest week data for each route
    latest_data = df.copy()
    latest_data['week_of_year'] = latest_data['Order_Date'].dt.isocalendar().week
    
    latest_week = latest_data.groupby('Route_ID').agg({
        'Is_Late': 'mean',
        'Total_Cost': 'mean',
        'Bad_Rating': 'mean',
        'Distance_KM': 'mean',
        'Traffic_Delay_Minutes': 'mean',
        'Order_ID': 'count',
        'week_of_year': 'max'
    }).reset_index()
    
    latest_week.columns = ['Route_ID', 'delay_rate', 'avg_cost', 'bad_rating_rate', 
                           'distance', 'traffic_delay', 'order_count', 'week']
    
    # Calculate current pain
    max_cost = latest_week['avg_cost'].max()
    if max_cost > 0:
        latest_week['current_pain'] = (
            latest_week['delay_rate'] + 
            (latest_week['avg_cost'] / max_cost) + 
            latest_week['bad_rating_rate']
        ) / 3 * 100
    else:
        latest_week['current_pain'] = 0
    
    # Prepare features for prediction
    latest_week['prev_pain'] = latest_week['current_pain']
    latest_week['prev_delay'] = latest_week['delay_rate']
    latest_week['prev_cost'] = latest_week['avg_cost']
    latest_week['week'] = latest_week['week'] + 1  # Next week
    
    feature_cols = ['prev_pain', 'prev_delay', 'prev_cost', 'distance', 
                    'traffic_delay', 'order_count', 'week']
    
    X_pred = latest_week[feature_cols]
    
    # Predict
    predictions = model.predict(X_pred)
    latest_week['predicted_pain'] = predictions
    latest_week['pain_change'] = latest_week['predicted_pain'] - latest_week['current_pain']
    
    return latest_week[['Route_ID', 'current_pain', 'predicted_pain', 'pain_change']].sort_values(
        'predicted_pain', ascending=False
    )


# Main Application

def main():
    # Header
    st.title("NexGen Logistics - Delivery Pain Index Dashboard")
    st.markdown("Analysis of operational bottlenecks across the delivery network")
    st.markdown("---")
    
    # Load data
    with st.spinner('Loading data...'):
        raw_data = load_data()
        master_df = preprocess_data(raw_data)
    
    # Sidebar Filters
    st.sidebar.header("Dashboard Controls")
    
    # Date range filter
    st.sidebar.subheader("Time Period")
    min_date = master_df['Order_Date'].min().date()
    max_date = master_df['Order_Date'].max().date()
    
    date_range = st.sidebar.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    # Handle single date selection
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date = end_date = date_range
    
    # Filter data by date
    filtered_df = master_df[
        (master_df['Order_Date'].dt.date >= start_date) &
        (master_df['Order_Date'].dt.date <= end_date)
    ]
    
    # Pain Index Weights
    st.sidebar.subheader("Pain Index Weights")
    st.sidebar.markdown("Adjust importance of each factor:")
    
    alpha = st.sidebar.slider("Delay Weight", 0.0, 2.0, 1.0, 0.1)
    beta = st.sidebar.slider("Cost Weight", 0.0, 2.0, 1.0, 0.1)
    gamma = st.sidebar.slider("Complaint Weight", 0.0, 2.0, 1.0, 0.1)
    
    # Grouping option
    st.sidebar.subheader("Analysis Grouping")
    group_by = st.sidebar.selectbox(
        "Group Pain Index By:",
        ["Route_ID", "Origin", "Destination"]
    )
    
    # Additional filters
    st.sidebar.subheader("Additional Filters")
    
    carriers = ['All'] + sorted(filtered_df['Carrier'].unique().tolist())
    selected_carrier = st.sidebar.selectbox("Carrier", carriers)
    
    if selected_carrier != 'All':
        filtered_df = filtered_df[filtered_df['Carrier'] == selected_carrier]
    
    priorities = ['All'] + sorted(filtered_df['Priority'].unique().tolist())
    selected_priority = st.sidebar.selectbox("Priority", priorities)
    
    if selected_priority != 'All':
        filtered_df = filtered_df[filtered_df['Priority'] == selected_priority]
    
    # Calculate pain index with current filters
    pain_df = calculate_pain_index(filtered_df, alpha, beta, gamma, group_by)
    
    # Key Performance Indicators
    st.header("Key Performance Indicators")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            "Total Orders",
            f"{len(filtered_df):,}",
            delta=None
        )
    
    with col2:
        late_pct = (filtered_df['Is_Late'].sum() / len(filtered_df) * 100)
        st.metric(
            "Late Deliveries",
            f"{late_pct:.1f}%",
            delta=f"{late_pct - 50:.1f}%",
            delta_color="inverse"
        )
    
    with col3:
        avg_cost = filtered_df['Total_Cost'].mean()
        st.metric(
            "Avg Total Cost",
            f"₹{avg_cost:.2f}",
            delta=None
        )
    
    with col4:
        avg_rating = filtered_df['Final_Rating'].mean()
        st.metric(
            "Avg Rating",
            f"{avg_rating:.2f}/5",
            delta=f"{avg_rating - 3:.2f}",
            delta_color="normal"
        )
    
    with col5:
        avg_pain = pain_df['Pain_Score'].mean()
        st.metric(
            "Avg Pain Score",
            f"{avg_pain:.1f}",
            delta=None
        )
    
    # Visualizations
    
    st.header("Pain Index Heatmap")
    st.markdown("Geographic visualization of operational pain across routes")
    
    if 'Origin' in pain_df.columns and 'Destination' in pain_df.columns:
        heatmap_fig = create_pain_heatmap(pain_df)
        st.plotly_chart(heatmap_fig, use_container_width=True)
    else:
        st.info("Heatmap requires route-level grouping. Change grouping in sidebar.")
    
    # Two-column layout for next visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("Pain Index Trend")
        freq = st.selectbox("Time Aggregation:", ["Daily", "Weekly", "Monthly"])
        freq_map = {"Daily": "D", "Weekly": "W", "Monthly": "M"}
        
        ts_fig = create_time_series(filtered_df, freq_map[freq])
        st.plotly_chart(ts_fig, use_container_width=True)
    
    with col2:
        st.header("Delivery Status")
        status_fig = create_delivery_status_chart(filtered_df)
        st.plotly_chart(status_fig, use_container_width=True)
    
    # Cost Analysis Section
    st.header("Cost Analysis")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        top_n = st.slider("Number of top routes to display:", 5, 20, 10)
        cost_fig = create_cost_breakdown(pain_df, top_n)
        st.plotly_chart(cost_fig, use_container_width=True)
    
    with col2:
        if 'Route_ID' in pain_df.columns:
            st.subheader("Route Details")
            selected_route = st.selectbox(
                "Select route for detailed breakdown:",
                pain_df.nlargest(20, 'Pain_Score')['Route_ID'].tolist()
            )
            
            if selected_route:
                detail_fig = create_detailed_cost_breakdown(filtered_df, selected_route)
                st.plotly_chart(detail_fig, use_container_width=True)
        else:
            st.info("Route-level cost breakdown available when grouping by 'Route_ID'")
    
    # Feedback Analysis
    st.header("Customer Feedback Analysis")
    feedback_fig = create_feedback_analysis(filtered_df)
    st.plotly_chart(feedback_fig, use_container_width=True)
    
    # Top Pain Hotspots Table
    st.header("Top Pain Hotspots")
    st.markdown("Routes requiring immediate attention")
    
    # Display top pain routes
    display_cols = [col for col in ['Route_ID', 'Origin', 'Destination', 'Pain_Score', 
                                     'late_pct', 'avg_total_cost', 'bad_rating_pct', 
                                     'num_orders', 'Pain_Level'] if col in pain_df.columns]
    
    top_pain = pain_df[display_cols].head(20).copy()
    
    # Format percentages and values
    if 'late_pct' in top_pain.columns:
        top_pain['late_pct'] = (top_pain['late_pct'] * 100).round(1)
    if 'bad_rating_pct' in top_pain.columns:
        top_pain['bad_rating_pct'] = (top_pain['bad_rating_pct'] * 100).round(1)
    if 'avg_total_cost' in top_pain.columns:
        top_pain['avg_total_cost'] = top_pain['avg_total_cost'].round(2)
    if 'Pain_Score' in top_pain.columns:
        top_pain['Pain_Score'] = top_pain['Pain_Score'].round(1)
    
    # Rename columns for display
    column_rename = {
        'Route_ID': 'Route',
        'Pain_Score': 'Pain Score',
        'late_pct': 'Late %',
        'avg_total_cost': 'Avg Cost (₹)',
        'bad_rating_pct': 'Bad Rating %',
        'num_orders': 'Orders',
        'Pain_Level': 'Severity'
    }
    top_pain = top_pain.rename(columns=column_rename)
    
    st.dataframe(
        top_pain,
        use_container_width=True,
        hide_index=True
    )
    
    # Export Results
    st.header("Export Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Download pain analysis
        csv_pain = pain_df.to_csv(index=False)
        st.download_button(
            label="Download Pain Analysis (CSV)",
            data=csv_pain,
            file_name=f"pain_analysis_{start_date}_{end_date}.csv",
            mime="text/csv"
        )
    
    with col2:
        # Download filtered raw data
        csv_filtered = filtered_df.to_csv(index=False)
        st.download_button(
            label="Download Filtered Data (CSV)",
            data=csv_filtered,
            file_name=f"filtered_orders_{start_date}_{end_date}.csv",
            mime="text/csv"
        )
    
    # Predictive Analytics Section
    st.markdown("---")
    st.header("Predictive Analytics - Route Performance Forecast")
    st.markdown("Machine learning model to predict pain scores for next period based on historical patterns")
    
    with st.spinner('Training predictive model...'):
        model, weekly_data, metrics = build_predictive_model(filtered_df)
    
    if model is not None:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Model Accuracy (R²)", f"{metrics['r2']:.3f}")
        with col2:
            st.metric("Mean Error", f"{metrics['mae']:.2f} points")
        with col3:
            st.metric("Training Samples", len(weekly_data))
        
        # Generate predictions
        predictions = predict_next_period_pain(model, filtered_df, pain_df)
        
        if predictions is not None and len(predictions) > 0:
            # Visualization of predictions
            fig = go.Figure()
            
            top_predictions = predictions.head(15)
            
            # Current pain bars
            fig.add_trace(go.Bar(
                name='Current Pain',
                y=top_predictions['Route_ID'],
                x=top_predictions['current_pain'],
                orientation='h',
                marker=dict(color='lightblue')
            ))
            
            # Predicted pain bars
            fig.add_trace(go.Bar(
                name='Predicted Pain (Next Period)',
                y=top_predictions['Route_ID'],
                x=top_predictions['predicted_pain'],
                orientation='h',
                marker=dict(color='coral')
            ))
            
            fig.update_layout(
                title='Pain Score Forecast: Current vs Predicted',
                xaxis_title='Pain Score',
                yaxis_title='Route',
                barmode='group',
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Prediction table
            st.subheader("Detailed Predictions")
            
            pred_display = predictions.head(20).copy()
            pred_display['current_pain'] = pred_display['current_pain'].round(1)
            pred_display['predicted_pain'] = pred_display['predicted_pain'].round(1)
            pred_display['pain_change'] = pred_display['pain_change'].round(1)
            
            # Add risk level
            pred_display['Risk Level'] = pred_display['predicted_pain'].apply(
                lambda x: 'Critical' if x > 75 else 'High' if x > 50 else 'Medium' if x > 25 else 'Low'
            )
            
            pred_display.columns = ['Route', 'Current Pain', 'Predicted Pain', 'Expected Change', 'Risk Level']
            
            st.dataframe(pred_display, use_container_width=True, hide_index=True)
            
            # Actionable insights
            st.subheader("Actionable Insights")
            
            worsening = predictions[predictions['pain_change'] > 5].head(5)
            improving = predictions[predictions['pain_change'] < -5].head(5)
            
            col1, col2 = st.columns(2)
            
            with col1:
                if len(worsening) > 0:
                    st.warning(f"""
                    **Routes Expected to Worsen**  
                    {len(worsening)} routes predicted to increase pain by >5 points  
                    Top concern: {worsening.iloc[0]['Route_ID']} (+{worsening.iloc[0]['pain_change']:.1f})
                    """)
                else:
                    st.success("No routes predicted to significantly worsen")
            
            with col2:
                if len(improving) > 0:
                    st.info(f"""
                    **Routes Expected to Improve**  
                    {len(improving)} routes predicted to decrease pain by >5 points  
                    Best improvement: {improving.iloc[0]['Route_ID']} ({improving.iloc[0]['pain_change']:.1f})
                    """)
                else:
                    st.info("No significant improvements predicted")
            
            # Feature importance
            st.subheader("Model Feature Importance")
            importance_df = pd.DataFrame({
                'Feature': list(metrics['feature_importance'].keys()),
                'Importance': list(metrics['feature_importance'].values())
            }).sort_values('Importance', ascending=False)
            
            fig_imp = px.bar(
                importance_df, 
                x='Importance', 
                y='Feature', 
                orientation='h',
                title='Which factors predict future pain?'
            )
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Insufficient route data for predictions. Need multiple time periods per route.")
    else:
        st.warning("Unable to build predictive model. Need more historical data across multiple time periods.")
    
    # Insights and Recommendations
    st.header("Automated Insights")
    
    # Generate insights
    if len(pain_df) > 0:
        top_route = pain_df.iloc[0]
        
        # Determine what to display based on grouping
        if 'Route_ID' in pain_df.columns:
            top_label = top_route.get('Route_ID', 'N/A')
        elif 'Origin' in pain_df.columns:
            top_label = f"Origin: {top_route.get('Origin', 'N/A')}"
        elif 'Destination' in pain_df.columns:
            top_label = f"Destination: {top_route.get('Destination', 'N/A')}"
        else:
            top_label = 'N/A'
        
        worst_origin = pain_df.groupby('Origin' if 'Origin' in pain_df.columns else pain_df.columns[0])['Pain_Score'].mean().idxmax() if len(pain_df) > 0 else 'N/A'
    else:
        top_label = 'N/A'
        worst_origin = 'N/A'
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        pain_score_val = pain_df.iloc[0].get('Pain_Score', 0) if len(pain_df) > 0 else 0
        st.info(f"""
        **Highest Pain Area**  
        {top_label}  
        Pain Score: {pain_score_val:.1f}
        """)
    
    with col2:
        critical_routes = len(pain_df[pain_df['Pain_Level'] == 'Critical']) if 'Pain_Level' in pain_df.columns and len(pain_df) > 0 else 0
        critical_pct = (critical_routes/len(pain_df)*100) if len(pain_df) > 0 else 0
        st.warning(f"""
        **Critical Areas**  
        {critical_routes} areas need immediate action  
        Representing {critical_pct:.1f}% of network
        """)
    
    with col3:
        high_cost_routes = len(pain_df[pain_df['avg_total_cost'] > pain_df['avg_total_cost'].quantile(0.75)]) if len(pain_df) > 0 else 0
        st.error(f"""
        **High Cost Areas**  
        {high_cost_routes} areas with costs in top 25%  
        Potential for optimization
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>NexGen Logistics Analytics Dashboard</p>
        <p>Built with Streamlit and Python</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
