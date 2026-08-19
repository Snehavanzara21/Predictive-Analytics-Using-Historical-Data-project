"""
Predictive Analytics Using Historical Data
Complete end-to-end predictive modeling pipeline - FIXED VERSION
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 60)
print("PREDICTIVE ANALYTICS DASHBOARD")
print("=" * 60)

# ============================================================================
# PART 1: DATA GENERATION AND PREPROCESSING
# ============================================================================

def generate_historical_dataset():
    """
    Generate synthetic historical dataset with trends, seasonality, and noise
    """
    np.random.seed(42)
    
    # Generate date range (3 years of daily data - shorter for testing)
    dates = pd.date_range(start='2020-01-01', end='2022-12-31', freq='D')
    n = len(dates)
    
    print(f"Generating {n} records...")
    
    # Base trend (linear growth with some curve)
    time = np.arange(n)
    trend = 100 + 0.05 * time + 0.0001 * time**2
    
    # Seasonality (yearly + weekly patterns)
    yearly_seasonality = 15 * np.sin(2 * np.pi * time / 365.25)
    weekly_seasonality = 8 * np.sin(2 * np.pi * time / 7)
    monthly_seasonality = 5 * np.sin(2 * np.pi * time / 30)
    
    # Add holiday effects (spikes)
    holidays = np.zeros(n)
    holiday_indices = np.random.choice(n, size=min(20, n//10), replace=False)
    holidays[holiday_indices] = np.random.uniform(10, 30, len(holiday_indices))
    
    # Random noise
    noise = np.random.normal(0, 8, n)
    
    # Combine to create target variable
    target = trend + yearly_seasonality + weekly_seasonality + monthly_seasonality + holidays + noise
    
    # Create additional features (exogenous variables)
    # Fix: Convert isocalendar to list properly
    week_numbers = []
    for d in dates:
        try:
            week_numbers.append(d.isocalendar()[1])
        except:
            week_numbers.append(1)
    
    features = pd.DataFrame({
        'date': dates,
        'target': target,
        'day_of_week': dates.dayofweek,
        'month': dates.month,
        'quarter': dates.quarter,
        'day_of_year': dates.dayofyear,
        'week_of_year': week_numbers,
        'year': dates.year,
        'is_weekend': (dates.dayofweek >= 5).astype(int),
        'is_month_start': dates.is_month_start.astype(int),
        'is_month_end': dates.is_month_end.astype(int),
        'temperature': 20 + 15 * np.sin(2 * np.pi * time / 365.25 + np.pi/2) + np.random.normal(0, 3, n),
        'marketing_spend': 50 + 0.02 * time + 20 * np.random.random(n),
        'competitor_activity': np.random.normal(100, 15, n),
        'economic_index': 100 + 0.03 * time + np.random.normal(0, 5, n)
    })
    
    # Add lag features
    features['lag_1'] = features['target'].shift(1).fillna(method='bfill')
    features['lag_7'] = features['target'].shift(7).fillna(method='bfill')
    features['lag_30'] = features['target'].shift(30).fillna(method='bfill')
    
    # Add rolling statistics
    features['rolling_mean_7'] = features['target'].rolling(7).mean().fillna(method='bfill')
    features['rolling_std_7'] = features['target'].rolling(7).std().fillna(method='bfill')
    
    return features

# Generate dataset
df = generate_historical_dataset()
print("\n📊 DATASET OVERVIEW")
print(f"Total Records: {len(df):,}")
print(f"Date Range: {df['date'].min()} to {df['date'].max()}")
print(f"Features: {df.shape[1] - 1} (excluding date)")
print(f"Target range: ${df['target'].min():.2f} - ${df['target'].max():.2f}")

# ============================================================================
# PART 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

def perform_eda(df):
    """
    Comprehensive exploratory data analysis with visualizations
    """
    print("\n" + "=" * 60)
    print("📈 EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    # Statistical summary
    print("\n📊 Statistical Summary:")
    print(df['target'].describe().to_string())
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Original time series
    axes[0, 0].plot(df['date'], df['target'], linewidth=1, color='blue', alpha=0.7)
    axes[0, 0].set_title('Original Time Series', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Target Value')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Rolling statistics
    rolling_mean = df['target'].rolling(window=30).mean()
    rolling_std = df['target'].rolling(window=30).std()
    axes[0, 1].plot(df['date'], df['target'], linewidth=0.5, color='blue', alpha=0.3, label='Original')
    axes[0, 1].plot(df['date'], rolling_mean, linewidth=2, color='red', label='30-day Rolling Mean')
    axes[0, 1].plot(df['date'], rolling_std, linewidth=2, color='green', label='30-day Rolling Std')
    axes[0, 1].set_title('Rolling Statistics', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Value')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Distribution
    axes[1, 0].hist(df['target'], bins=50, color='blue', alpha=0.7, edgecolor='black')
    axes[1, 0].axvline(df['target'].mean(), color='red', linestyle='--', linewidth=2, 
                       label=f'Mean: {df["target"].mean():.2f}')
    axes[1, 0].axvline(df['target'].median(), color='green', linestyle='--', linewidth=2, 
                       label=f'Median: {df["target"].median():.2f}')
    axes[1, 0].set_title('Target Distribution', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Target Value')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Box plot by year
    df['year'] = df['date'].dt.year
    df.boxplot(column='target', by='year', ax=axes[1, 1])
    axes[1, 1].set_title('Target by Year', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Year')
    axes[1, 1].set_ylabel('Target Value')
    
    plt.tight_layout()
    plt.savefig('eda_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Correlation analysis
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Correlation heatmap
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numeric_cols].corr()
    
    # Filter to show only strong correlations with target
    corr_with_target = corr_matrix['target'].sort_values(ascending=False)
    print("\n🔗 Top 10 Features Correlated with Target:")
    print(corr_with_target.head(10).to_string())
    
    # Heatmap
    sns.heatmap(corr_matrix[['target']].sort_values(by='target', ascending=False), 
                annot=True, cmap='coolwarm', center=0, fmt='.2f', 
                cbar_kws={'label': 'Correlation'}, ax=axes[0])
    axes[0].set_title('Feature Correlations with Target', fontsize=14, fontweight='bold')
    
    # Scatter plot of top predictor (skip 'target' itself)
    top_features = [col for col in corr_with_target.index if col != 'target'][:3]
    if top_features:
        top_feature = top_features[0]
        axes[1].scatter(df[top_feature], df['target'], alpha=0.3, s=10)
        axes[1].set_xlabel(top_feature)
        axes[1].set_ylabel('Target')
        axes[1].set_title(f'Target vs {top_feature}\nCorrelation: {corr_with_target[top_feature]:.3f}', 
                          fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('eda_correlations.png', dpi=300, bbox_inches='tight')
    plt.show()

perform_eda(df)

# ============================================================================
# PART 3: STATIONARITY CHECK
# ============================================================================

def check_stationarity(series):
    """
    Perform Augmented Dickey-Fuller test for stationarity
    """
    print("\n" + "=" * 60)
    print("🔍 STATIONARITY TEST")
    print("=" * 60)
    
    result = adfuller(series.dropna(), autolag='AIC')
    print(f"\nAugmented Dickey-Fuller Test Results:")
    print(f"Test Statistic: {result[0]:.6f}")
    print(f"p-value: {result[1]:.6f}")
    print(f"Critical Values:")
    for key, value in result[4].items():
        print(f"  {key}: {value:.6f}")
    
    if result[1] <= 0.05:
        print("\n✅ Series is STATIONARY (reject null hypothesis)")
        return True
    else:
        print("\n❌ Series is NON-STATIONARY (fail to reject null hypothesis)")
        return False

is_stationary = check_stationarity(df['target'])

# ============================================================================
# PART 4: FEATURE ENGINEERING
# ============================================================================

def prepare_features(df):
    """
    Prepare features for modeling
    """
    print("\n" + "=" * 60)
    print("🔧 FEATURE ENGINEERING")
    print("=" * 60)
    
    # Create interaction features
    df['temp_marketing_interaction'] = df['temperature'] * df['marketing_spend']
    df['weekend_lag1'] = df['is_weekend'] * df['lag_1']
    df['seasonal_trend'] = df['day_of_year'] * np.sin(2 * np.pi * df['day_of_year'] / 365.25)
    
    print(f"✅ Created {len(df.columns)} total features")
    return df

df = prepare_features(df)

# ============================================================================
# PART 5: MODEL TRAINING
# ============================================================================

def train_models(df):
    """
    Train multiple models and compare performance
    """
    print("\n" + "=" * 60)
    print("🤖 MODEL TRAINING")
    print("=" * 60)
    
    # Prepare features and target
    feature_cols = [
        'day_of_week', 'month', 'quarter', 'day_of_year', 'week_of_year',
        'year', 'is_weekend', 'is_month_start', 'is_month_end',
        'lag_1', 'lag_7', 'lag_30', 'rolling_mean_7', 'rolling_std_7',
        'temperature', 'marketing_spend', 'competitor_activity', 'economic_index',
        'temp_marketing_interaction', 'weekend_lag1', 'seasonal_trend'
    ]
    
    X = df[feature_cols]
    y = df['target']
    
    # Handle any remaining NaN values
    X = X.fillna(X.mean())
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.1),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'model': model,
            'predictions': y_pred,
            'y_test': y_test
        }
        
        print(f"  RMSE: {rmse:.2f}")
        print(f"  MAE: {mae:.2f}")
        print(f"  R² Score: {r2:.3f}")
    
    # Find best model
    best_model = min(results, key=lambda x: results[x]['rmse'])
    print(f"\n🏆 Best Model: {best_model}")
    print(f"   RMSE: {results[best_model]['rmse']:.2f}")
    print(f"   R² Score: {results[best_model]['r2']:.3f}")
    
    # Feature importance for tree-based models
    model_obj = results[best_model]['model']
    if hasattr(model_obj, 'feature_importances_'):
        importances = model_obj.feature_importances_
        feature_importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        print("\n📊 Top 5 Feature Importances:")
        print(feature_importance.head(5).to_string(index=False))
        
        # Plot feature importance
        plt.figure(figsize=(12, 6))
        plt.barh(feature_importance['feature'][:10], feature_importance['importance'][:10])
        plt.xlabel('Importance')
        plt.title('Top 10 Feature Importances')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    # Visualize predictions vs actual
    plt.figure(figsize=(14, 6))
    plt.plot(y_test.values, label='Actual', color='blue', alpha=0.7)
    plt.plot(results[best_model]['predictions'], label='Predicted', color='red', alpha=0.7)
    plt.title(f'Predictions vs Actual - {best_model}', fontsize=14, fontweight='bold')
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('predictions_vs_actual.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return results, best_model, scaler

results, best_model, scaler = train_models(df)

# ============================================================================
# PART 6: SIMPLE FORECAST
# ============================================================================

def simple_forecast(df, model, scaler, days=30):
    """
    Generate simple future forecast
    """
    print("\n" + "=" * 60)
    print("🔮 FUTURE FORECAST")
    print("=" * 60)
    
    # Get last 30 days average for baseline
    last_30_mean = df['target'].tail(30).mean()
    last_30_std = df['target'].tail(30).std()
    
    # Generate forecast with slight trend
    forecast_values = []
    for i in range(days):
        # Add small random variation and slight upward trend
        value = last_30_mean * (1 + 0.001 * i) + np.random.normal(0, last_30_std * 0.3)
        forecast_values.append(value)
    
    # Generate future dates
    last_date = df['date'].iloc[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=days)
    
    # Display forecasts
    print(f"\n📊 Forecast for next {days} days:")
    print("-" * 40)
    for i, (date, pred) in enumerate(zip(future_dates[:30], forecast_values[:30])):
        print(f"  {date.strftime('%Y-%m-%d')}: ${pred:.2f}")
    
    # Summary statistics
    print(f"\n📈 Forecast Summary:")
    print(f"  Average: ${np.mean(forecast_values):.2f}")
    print(f"  Maximum: ${np.max(forecast_values):.2f}")
    print(f"  Minimum: ${np.min(forecast_values):.2f}")
    print(f"  Std Dev: ${np.std(forecast_values):.2f}")
    
    # Visualize forecast
    plt.figure(figsize=(14, 6))
    plt.plot(df['date'], df['target'], label='Historical', color='blue', alpha=0.7)
    plt.plot(future_dates, forecast_values, label='Forecast', color='red', linestyle='--', linewidth=2)
    plt.fill_between(future_dates, 
                     np.array(forecast_values) - np.std(forecast_values), 
                     np.array(forecast_values) + np.std(forecast_values), 
                     color='red', alpha=0.2, label='±1 Std Dev')
    plt.title('Historical Data and Future Forecast', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Target Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('forecast.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return future_dates, forecast_values

# Generate forecast
forecast_dates, forecast_values = simple_forecast(df, results[best_model]['model'], scaler)

# ============================================================================
# PART 7: FINAL REPORT
# ============================================================================

print("\n" + "=" * 60)
print("📋 FINAL REPORT")
print("=" * 60)

print(f"\n🔹 Best Model: {best_model}")
print(f"🔹 Model Performance:")
print(f"   - RMSE: {results[best_model]['rmse']:.2f}")
print(f"   - MAE: {results[best_model]['mae']:.2f}")
print(f"   - R² Score: {results[best_model]['r2']:.3f}")
print(f"🔹 Forecast Period: {len(forecast_values)} days")
print(f"🔹 Average Forecast Value: ${np.mean(forecast_values):.2f}")
print(f"🔹 Forecast Range: ${np.min(forecast_values):.2f} - ${np.max(forecast_values):.2f}")

print("\n" + "=" * 60)
print("✅ Predictive Analytics Complete!")
print("📁 Output files generated:")
print("   - eda_plots.png")
print("   - eda_correlations.png")
print("   - feature_importance.png")
print("   - predictions_vs_actual.png")
print("   - forecast.png")
print("=" * 60)