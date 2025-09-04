import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
import xgboost as xgb
import lightgbm as lgb
import warnings
from sklearn.ensemble import StackingRegressor
import shap
warnings.filterwarnings('ignore')

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 100)

# =============================================
# 1. DATA LOADING & EXPLORATORY DATA ANALYSIS
# =============================================

train_df = pd.read_csv('C:/MyData/OpenScienceHub/Precipitation_hackaton/train.csv')
test_df = pd.read_csv('C:/MyData/OpenScienceHub/Precipitation_hackaton/test.csv')

precip_cols = [
    'PRCP', 'PRCP_CHELSA', 'PRCP_ERA5', 'PRCP_TOTAL_IMERG', 'PRCP_LIQUID_IMERG', 'PRCP_ICE_IMERG'
]
for col in precip_cols:
    neg_count = (train_df[col] < 0).sum()
    print(f"Negative values in {col}: {neg_count}")

feature_cols = [col for col in train_df.columns if col != 'PRCP' and col != 'TMIN_GEOM' and col != 'TMAX_GEOM']
for col in feature_cols:
    if train_df[col].dtype in [np.float64, np.int64]:
        neg_count = (train_df[col] < 0).sum()
        print(f"Negative values in test data {col}: {neg_count}")

print("\n" + "="*50)
print("DATA INFO")
print("="*50)
print("\nTrain data info:")
print(train_df.info())
print("\nMissing values in train:")
print(train_df.isnull().sum())
print("\nMissing values in test:")
print(test_df.isnull().sum())

print("\n" + "="*50)
print("BASIC STATISTICS")
print("="*50)
print(train_df.describe())

print("\n" + "="*50)
print("TARGET VARIABLE ANALYSIS")
print("="*50)
print("\nMin DATE value in train_df:", train_df['DATE'].min())
print("\nMax DATE value in train_df:", train_df['DATE'].max())
print(f"Min precipitation: {train_df['PRCP'].min()}")
print(f"Max precipitation: {train_df['PRCP'].max()}")
print(f"Mean precipitation: {train_df['PRCP'].mean():.2f}")
print(f"Median precipitation: {train_df['PRCP'].median():.2f}")

plt.figure(figsize=(14, 6))
for i, col in enumerate(precip_cols):
    plt.subplot(2, 3, i+1)
    sns.histplot(train_df[col], bins=30, kde=False, color='skyblue')  #
    plt.title(f'Distribution of {col}')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 8))
corr = train_df[precip_cols].corr()
sns.heatmap(corr, annot=False, cmap='coolwarm', fmt=".2f")  
plt.title('Correlation Heatmap of Precipitation Features')
plt.show()

train_df['PRCP_LOG'] = np.log1p(train_df['PRCP'])
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)
print("\nTrain columns:", train_df.columns.tolist())

# =============================================
# 2. FEATURE ENGINEERING
# =============================================

features = [
    'PRCP_CHELSA', 'PRCP_ERA5', 'PRCP_TOTAL_IMERG'
]

# Add interaction features and polynomial features
for col in features:
    train_df[f'{col}_SQ'] = train_df[col] ** 2
    test_df[f'{col}_SQ'] = test_df[col] ** 2
train_df['CHELSA_ERA5'] = train_df['PRCP_CHELSA'] * train_df['PRCP_ERA5']
test_df['CHELSA_ERA5'] = test_df['PRCP_CHELSA'] * test_df['PRCP_ERA5']
features += [f'{col}_SQ' for col in features] + ['CHELSA_ERA5']

# Add polynomial features for more non-linearity
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(train_df[features].fillna(0))
X_poly_test = poly.transform(test_df[features].fillna(0))
poly_feature_names = poly.get_feature_names_out(features)

# Apply log1p transformation to features and target
for col in ['PRCP_CHELSA', 'PRCP_ERA5', 'PRCP_TOTAL_IMERG', 'PRCP_LIQUID_IMERG', 'PRCP_ICE_IMERG']:
    train_df[col] = np.log1p(train_df[col])
    test_df[col] = np.log1p(test_df[col])
train_df['PRCP'] = np.log1p(train_df['PRCP'])

X = pd.DataFrame(X_poly, columns=poly_feature_names)
y = train_df['PRCP']

X = X.fillna(X.mean())

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# =============================================
# 3. MODEL TRAINING & ENSEMBLE (with hyperparameter tuning)
# =============================================

models = {
    'RandomForest': RandomForestRegressor(criterion='poisson', n_estimators=80, max_depth=8, min_samples_split=8, random_state=42, n_jobs=-1),  #
    'GradientBoosting': GradientBoostingRegressor(n_estimators=80, learning_rate=0.07, max_depth=4, random_state=42),  
    'XGBoost': xgb.XGBRegressor(n_estimators=80, learning_rate=0.07, max_depth=4, random_state=42, n_jobs=-1, verbosity=0),
    'LightGBM': lgb.LGBMRegressor(n_estimators=80, learning_rate=0.07, max_depth=4, random_state=42, n_jobs=-1)
}

results = {}
cv = KFold(n_splits=3, shuffle=True, random_state=42)  
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_val_scaled)
    r2 = r2_score(y_val, y_pred)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    cv_score = cross_val_score(model, X, y, cv=cv, scoring='r2', n_jobs=-1).mean()
    results[name] = {'r2': r2, 'rmse': rmse, 'cv_r2': cv_score}
    print(f"{name} - R2 Score: {r2:.3f}, RMSE: {rmse:.3f}, CV R2: {cv_score:.3f}")

stack = StackingRegressor(
    estimators=[
        ('rf', models['RandomForest']),
        ('gb', models['GradientBoosting']),
        ('xgb', models['XGBoost']),
        ('lgb', models['LightGBM'])
    ],
    final_estimator=Ridge(alpha=0.5),
    n_jobs=-1
)
stack.fit(X_train_scaled, y_train)
y_pred_stack = stack.predict(X_val_scaled)
r2_stack = r2_score(y_val, y_pred_stack)
rmse_stack = np.sqrt(mean_squared_error(y_val, y_pred_stack))
print(f"Stacking Ensemble - R2 Score: {r2_stack:.3f}, RMSE: {rmse_stack:.3f}")

best_model_name = max(results, key=lambda k: results[k]['r2'])
best_model = models[best_model_name]
if r2_stack > results[best_model_name]['r2']:
    best_model_name = 'StackingEnsemble'
    best_model = stack
    y_pred_best = y_pred_stack
else:
    y_pred_best = best_model.predict(X_val_scaled)

# =============================================
# 4. PREDICTION & SUBMISSION
# =============================================

X_test = pd.DataFrame(X_poly_test, columns=poly_feature_names).fillna(X.mean())
X_test_scaled = scaler.transform(X_test)
test_pred = best_model.predict(X_test_scaled)
test_df['PRCP_PRED'] = test_pred

print("\nFirst few predicted PRCP values for test set:")
print(test_df[['HACKATHON_ID', 'PRCP_PRED']].head())
test_df[['HACKATHON_ID', 'PRCP_PRED']].to_csv('C:/MyData/OpenScienceHub/Precipitation_hackaton/submission.csv', index=False)
print("Predictions saved to submission.csv")

# =============================================
# 5. VISUALIZATION & INTERPRETATION
# =============================================

plt.figure(figsize=(7,7))
sns.scatterplot(x=y_val, y=y_pred_best, alpha=0.5, color='navy')
plt.xlabel('Observed PRCP (log-transformed)')
plt.ylabel('Predicted PRCP (log-transformed)')
plt.title(f'Observed vs Predicted PRCP ({best_model_name})')
plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--')
plt.grid(True)
plt.show()

# Feature importance plot
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
elif hasattr(best_model, 'coef_'):
    importances = best_model.coef_
else:
    importances = None

if importances is not None:
    plt.figure(figsize=(8,5))
    sns.barplot(x=features, y=importances)
    plt.title(f'Feature Importances ({best_model_name})')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# Residual plot
plt.figure(figsize=(7,5))
residuals = y_val - y_pred_best
sns.histplot(residuals, bins=30, kde=False, color='orange')  
plt.title('Residuals Distribution')
plt.xlabel('Residual (Observed - Predicted)')
plt.show()



