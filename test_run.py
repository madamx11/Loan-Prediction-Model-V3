# ── Core Libraries ──────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import time
import os
import json
import joblib
from pathlib import Path

# ── scikit-learn ────────────────────────────────────────────────────────
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score,
    RandomizedSearchCV, GridSearchCV
)
from sklearn.preprocessing import (
    StandardScaler, LabelEncoder, OrdinalEncoder, OneHotEncoder,
    FunctionTransformer
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, ExtraTreesClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, balanced_accuracy_score, matthews_corrcoef,
    cohen_kappa_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score
)

# ── Boosting Libraries (graceful fallback) ──────────────────────────────
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠️  xgboost not installed — skipping XGBClassifier")

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
    print("⚠️  lightgbm not installed — skipping LGBMClassifier")

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False
    print("⚠️  catboost not installed — skipping CatBoostClassifier")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("⚠️  shap not installed — skipping SHAP analysis")

# ── Settings ────────────────────────────────────────────────────────────
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 100)
pd.set_option('display.float_format', lambda x: f'{x:.4f}')

# ── Plot Style ──────────────────────────────────────────────────────────
sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)
plt.rcParams.update({
    'figure.figsize': (12, 6),
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'figure.dpi': 100,
    'savefig.dpi': 150,
    'font.family': 'sans-serif',
})

PALETTE_BINARY = ['#e74c3c', '#2ecc71']   # Rejected=Red, Approved=Green
PALETTE_RISK   = ['#2ecc71', '#82e0aa', '#f9e79f', '#e74c3c', '#922b21']

print("✅ All libraries loaded successfully.")
print(f"   Random state fixed to {RANDOM_STATE}")

# ── Load ────────────────────────────────────────────────────────────────
DATA_PATH = 'payday_loan_approval_dataset_v3.csv'
df = pd.read_csv(DATA_PATH)
print(f"✅ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ── Shape & Memory ──────────────────────────────────────────────────────
print(f"Shape        : {df.shape}")
print(f"Memory Usage : {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
print(f"\nColumn Names ({len(df.columns)}):")
for i, col in enumerate(df.columns, 1):
    print(f"  {i:>2}. {col}")

# ── Data Types ──────────────────────────────────────────────────────────
print("Data Types:")
print(df.dtypes.to_string())

# ── First Rows ──────────────────────────────────────────────────────────
df.head(10)

# ── Last Rows ───────────────────────────────────────────────────────────
df.tail(5)

# ── Random Samples ──────────────────────────────────────────────────────
df.sample(5, random_state=RANDOM_STATE)

# ── Descriptive Statistics (Numerical) ──────────────────────────────────
df.describe().T

# ── Descriptive Statistics (Categorical) ────────────────────────────────
df.describe(include='object').T

# ── Target Distribution ─────────────────────────────────────────────────
target_counts = df['LOAN_STATUS'].value_counts()
target_pct    = df['LOAN_STATUS'].value_counts(normalize=True) * 100
print("Target Distribution:")
print(pd.DataFrame({'Count': target_counts, 'Percentage': target_pct.round(2)}))

# ── Unique Values ───────────────────────────────────────────────────────
unique_df = pd.DataFrame({
    'Unique': df.nunique(),
    'Dtype': df.dtypes,
    'Sample': [df[c].dropna().iloc[0] if len(df[c].dropna()) > 0 else None for c in df.columns]
}).sort_values('Unique')
unique_df

# ── Missing Values ──────────────────────────────────────────────────────
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing': missing, 'Percent': missing_pct})
missing_df = missing_df[missing_df['Missing'] > 0].sort_values('Percent', ascending=False)
if len(missing_df) == 0:
    print("✅ No missing values found in the dataset.")
else:
    print(missing_df)

# ── Duplicate Rows ──────────────────────────────────────────────────────
dup_count = df.duplicated().sum()
print(f"Duplicate rows: {dup_count}")

# ── Constant Columns ────────────────────────────────────────────────────
constant_cols = [c for c in df.columns if df[c].nunique() <= 1]
print(f"Constant columns: {constant_cols if constant_cols else 'None'}")

# ── Near-Zero Variance ──────────────────────────────────────────────────
nzv = [c for c in df.select_dtypes(include='number').columns if df[c].std() < 0.01]
print(f"Near-zero variance columns: {nzv if nzv else 'None'}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Countplot
sns.countplot(x='LOAN_STATUS', data=df, palette=PALETTE_BINARY, ax=axes[0],
              order=['REJECTED', 'APPROVED'])
axes[0].set_title('Loan Status Distribution')
for p in axes[0].patches:
    axes[0].annotate(f'{int(p.get_height()):,}\n({p.get_height()/len(df)*100:.1f}%)',
                     (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha='center', va='bottom', fontsize=11)

# Pie chart
df['LOAN_STATUS'].value_counts().plot.pie(
    autopct='%1.1f%%', colors=PALETTE_BINARY[::-1], startangle=90,
    ax=axes[1], labels=['APPROVED', 'REJECTED'], textprops={'fontsize': 12}
)
axes[1].set_ylabel('')
axes[1].set_title('Approval Ratio')

plt.tight_layout()
plt.savefig('fig_target_distribution.png', bbox_inches='tight')
plt.show()

risk_order = ['Very Low Risk', 'Low Risk', 'Moderate Risk', 'High Risk', 'Very High Risk']
fig, ax = plt.subplots(figsize=(10, 5))
sns.countplot(x='APPLICANT_RISK_TIER', data=df, palette=PALETTE_RISK, order=risk_order, ax=ax)
ax.set_title('Applicant Risk Tier Distribution')
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width()/2., p.get_height()),
                ha='center', va='bottom', fontsize=10)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('fig_risk_tier_distribution.png', bbox_inches='tight')
plt.show()

# Identify numerical columns (excluding ID, target, score, tier)
EXCLUDE_COLS = ['APPLICANT_ID', 'LOAN_STATUS', 'BUSINESS_SCORE', 'APPLICANT_RISK_TIER']
num_cols = [c for c in df.select_dtypes(include='number').columns if c not in EXCLUDE_COLS]
cat_cols = [c for c in df.select_dtypes(include='object').columns if c not in EXCLUDE_COLS]

print(f"Numerical features ({len(num_cols)}): {num_cols}")
print(f"Categorical features ({len(cat_cols)}): {cat_cols}")

# ── Histograms + KDE for all numerical features ────────────────────────
n = len(num_cols)
ncols_plot = 4
nrows_plot = (n + ncols_plot - 1) // ncols_plot

fig, axes = plt.subplots(nrows_plot, ncols_plot, figsize=(22, 4 * nrows_plot))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    sns.histplot(df[col], kde=True, ax=axes[i], color='steelblue', edgecolor='white')
    axes[i].set_title(col, fontsize=10)
    axes[i].tick_params(labelsize=8)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Numerical Feature Distributions', fontsize=16, y=1.01)
plt.tight_layout()
plt.savefig('fig_numerical_distributions.png', bbox_inches='tight')
plt.show()

# ── Boxplots for all numerical features ─────────────────────────────────
fig, axes = plt.subplots(nrows_plot, ncols_plot, figsize=(22, 4 * nrows_plot))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    sns.boxplot(y=df[col], ax=axes[i], color='lightcoral')
    axes[i].set_title(col, fontsize=10)
    axes[i].tick_params(labelsize=8)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Numerical Feature Boxplots', fontsize=16, y=1.01)
plt.tight_layout()
plt.savefig('fig_numerical_boxplots.png', bbox_inches='tight')
plt.show()

stats_df = pd.DataFrame({
    'Mean': df[num_cols].mean(),
    'Median': df[num_cols].median(),
    'Std': df[num_cols].std(),
    'Min': df[num_cols].min(),
    'Max': df[num_cols].max(),
    'Skewness': df[num_cols].skew(),
    'Kurtosis': df[num_cols].kurtosis(),
    'Missing %': (df[num_cols].isnull().sum() / len(df) * 100).round(2),
}).round(4)
stats_df

for col in cat_cols:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # Countplot
    order = df[col].value_counts().index
    sns.countplot(y=col, data=df, order=order, palette='viridis', ax=axes[0])
    axes[0].set_title(f'{col} — Count')

    # Approval rate by category
    approval_rate = df.groupby(col)['LOAN_STATUS'].apply(
        lambda x: (x == 'APPROVED').mean() * 100
    ).reindex(order)
    approval_rate.plot.barh(ax=axes[1], color='seagreen')
    axes[1].set_title(f'{col} — Approval Rate (%)')
    axes[1].set_xlim(0, 100)

    plt.tight_layout()
    plt.savefig(f'fig_cat_{col.lower()}.png', bbox_inches='tight')
    plt.show()
    print(f"\n{col} value counts:\n{df[col].value_counts().to_string()}\n")

fig, axes = plt.subplots(nrows_plot, ncols_plot, figsize=(22, 5 * nrows_plot))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    sns.violinplot(x='LOAN_STATUS', y=col, data=df, palette=PALETTE_BINARY,
                   order=['REJECTED', 'APPROVED'], ax=axes[i], inner='quartile')
    axes[i].set_title(col, fontsize=10)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Feature Distributions by Loan Status', fontsize=16, y=1.01)
plt.tight_layout()
plt.savefig('fig_violin_by_target.png', bbox_inches='tight')
plt.show()

fig, ax = plt.subplots(figsize=(18, 14))
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, linewidths=0.5, ax=ax, annot_kws={'size': 7})
ax.set_title('Feature Correlation Matrix', fontsize=14)
plt.tight_layout()
plt.savefig('fig_correlation_heatmap.png', bbox_inches='tight')
plt.show()

selected_features = ['MONTHLY_INCOME', 'CIBIL_SCORE', 'DEBT_TO_INCOME_RATIO',
                     'CREDIT_UTILISATION_RATIO', 'INCOME_STABILITY_SCORE', 'LOAN_STATUS']
g = sns.pairplot(df[selected_features], hue='LOAN_STATUS', palette=PALETTE_BINARY,
                 diag_kind='kde', plot_kws={'alpha': 0.4, 's': 15})
g.figure.suptitle('Pairplot — Key Financial Features', y=1.02, fontsize=14)
plt.savefig('fig_pairplot.png', bbox_inches='tight')
plt.show()

# ── Drop leakage and ID columns ─────────────────────────────────────────
leak_cols = ['APPLICANT_ID', 'BUSINESS_SCORE', 'APPLICANT_RISK_TIER']
df_clean = df.drop(columns=leak_cols)
print(f"Dropped columns: {leak_cols}")
print(f"Remaining shape: {df_clean.shape}")

# ── Encode Target ───────────────────────────────────────────────────────
target_map = {'REJECTED': 0, 'APPROVED': 1}
df_clean['LOAN_STATUS'] = df_clean['LOAN_STATUS'].map(target_map)
print(f"\nTarget encoding: {target_map}")
print(f"Target distribution:\n{df_clean['LOAN_STATUS'].value_counts()}")

# ── Check for remaining issues ──────────────────────────────────────────
print("Missing values after cleaning:")
print(df_clean.isnull().sum().sum())

print("\nDuplicate rows after cleaning:")
print(df_clean.duplicated().sum())

print("\nData types:")
print(df_clean.dtypes)

# ── Separate features and target ─────────────────────────────────────────
TARGET = 'LOAN_STATUS'
X = df_clean.drop(columns=[TARGET]).copy()
y = df_clean[TARGET]

# ── Domain-aware interaction feature engineering ──────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    '''Create 12 nonlinear interaction features from raw banking variables.'''
    df = df.copy()
    eps = 1e-6  # avoid division by zero

    df['LOAN_TO_INCOME'] = (
        df['REQUESTED_LOAN_AMOUNT'] / (df['MONTHLY_INCOME'] + eps)
    )
    df['NET_DISPOSABLE_INCOME'] = (
        df['MONTHLY_INCOME']
        - df['FIXED_MONTHLY_COMMITMENTS']
        - df['AVERAGE_VARIABLE_MONTHLY_EXPENSES']
    )
    df['SAVINGS_RATE'] = (
        df['AVERAGE_MONTHLY_SAVINGS'] / (df['MONTHLY_INCOME'] + eps)
    )
    df['PAYMENT_RELIABILITY'] = (
        df['CREDIT_CARD_PAYMENT_HISTORY'] + df['UTILITY_PAYMENT_HISTORY']
    ) / 200.0
    df['CREDIT_STRESS_INDEX'] = (
        df['DEBT_TO_INCOME_RATIO'] * df['CREDIT_UTILISATION_RATIO']
    )
    df['CIBIL_DTI_SCORE'] = (
        df['CIBIL_SCORE'] * (1.0 - df['DEBT_TO_INCOME_RATIO'])
    )
    df['CIBIL_STABILITY'] = (
        df['CIBIL_SCORE'] * df['INCOME_STABILITY_SCORE'] / 100.0
    )
    df['DEFAULT_STRESS'] = (
        df['PREVIOUS_LOAN_DEFAULT'] * df['CREDIT_UTILISATION_RATIO']
    )
    df['LOAN_BURDEN'] = (
        df['REQUESTED_LOAN_AMOUNT'] / (df['AVERAGE_MONTHLY_SAVINGS'] + eps)
    )
    df['INCOME_LEVERAGE'] = (
        df['TOTAL_LIABILITIES'] / (df['MONTHLY_INCOME'] + eps)
    )
    df['DISPOSABLE_TO_LOAN'] = (
        df['NET_DISPOSABLE_INCOME']
        / (df['REQUESTED_LOAN_AMOUNT'] / 12.0 + eps)
    )
    df['RELIABILITY_CIBIL'] = df['PAYMENT_RELIABILITY'] * df['CIBIL_SCORE']
    return df

X = engineer_features(X)
ENGINEERED_COLS = [
    'LOAN_TO_INCOME', 'NET_DISPOSABLE_INCOME', 'SAVINGS_RATE',
    'PAYMENT_RELIABILITY', 'CREDIT_STRESS_INDEX', 'CIBIL_DTI_SCORE',
    'CIBIL_STABILITY', 'DEFAULT_STRESS', 'LOAN_BURDEN',
    'INCOME_LEVERAGE', 'DISPOSABLE_TO_LOAN', 'RELIABILITY_CIBIL'
]
print(f"Engineered {len(ENGINEERED_COLS)} interaction features.")
print(f"Total feature columns: {X.shape[1]}")
print("\\nEngineered feature statistics:")
X[ENGINEERED_COLS].describe().T[['mean','std','min','max']].round(4)

# ── Automatic column classification ──────────────────────────────────────
numerical_features = X.select_dtypes(include='number').columns.tolist()
categorical_features = X.select_dtypes(include='object').columns.tolist()

ordinal_cat_income_tax = ['INCOME_TAX_FILING_BEHAVIOUR']
income_tax_order = [['Non-Filer', 'Irregular Filer', 'Regular Filer']]
nominal_cat = [c for c in categorical_features if c not in ordinal_cat_income_tax]

print(f"Numerical features  ({len(numerical_features)}): {len(numerical_features) - len(ENGINEERED_COLS)} raw + {len(ENGINEERED_COLS)} engineered")
print(f"Nominal categorical ({len(nominal_cat)}): {nominal_cat}")
print(f"Ordinal categorical ({len(ordinal_cat_income_tax)}): {ordinal_cat_income_tax}")

def detect_outliers_iqr(dataframe, columns):
    """Detect outliers using IQR method and return summary."""
    results = []
    for col in columns:
        Q1 = dataframe[col].quantile(0.25)
        Q3 = dataframe[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        n_outliers = ((dataframe[col] < lower) | (dataframe[col] > upper)).sum()
        pct = n_outliers / len(dataframe) * 100
        results.append({
            'Feature': col, 'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
            'Lower': lower, 'Upper': upper,
            'Outliers': n_outliers, 'Outlier %': round(pct, 2)
        })
    return pd.DataFrame(results).sort_values('Outlier %', ascending=False)

outlier_report = detect_outliers_iqr(X, numerical_features)
outlier_report

from sklearn.linear_model import LinearRegression

def calculate_vif(dataframe, features):
    """Calculate VIF for numerical features."""
    vif_data = []
    X_vif = dataframe[features].dropna()
    for i, col in enumerate(features):
        y_vif = X_vif[col]
        X_others = X_vif.drop(columns=[col])
        r_squared = LinearRegression().fit(X_others, y_vif).score(X_others, y_vif)
        vif = 1 / (1 - r_squared) if r_squared < 1 else float('inf')
        vif_data.append({'Feature': col, 'VIF': round(vif, 2)})
    return pd.DataFrame(vif_data).sort_values('VIF', ascending=False)

vif_df = calculate_vif(X, numerical_features)
print("Variance Inflation Factor (VIF):")
print(vif_df.to_string(index=False))
print("\nVIF > 10 indicates high multicollinearity.")
print(f"Features with VIF > 10: {vif_df[vif_df['VIF'] > 10]['Feature'].tolist()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

print(f"Training set : {X_train.shape[0]:,} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"Test set     : {X_test.shape[0]:,} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
print(f"\nTarget distribution (train):\n{y_train.value_counts(normalize=True).round(4) * 100}")
print(f"\nTarget distribution (test):\n{y_test.value_counts(normalize=True).round(4) * 100}")

# ── Build two preprocessors: scaled (linear) and unscaled (tree) ────────

# Preprocessor for LINEAR / DISTANCE-BASED models — apply StandardScaler
linear_num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
linear_nom_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='if_binary'))
])
linear_ord_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ordinal', OrdinalEncoder(categories=income_tax_order, handle_unknown='use_encoded_value', unknown_value=-1))
])
scaled_preprocessor = ColumnTransformer(transformers=[
    ('num', linear_num_transformer, numerical_features),
    ('nom', linear_nom_transformer, nominal_cat),
    ('ord', linear_ord_transformer, ordinal_cat_income_tax),
], remainder='drop', verbose_feature_names_out=False)

# Preprocessor for TREE-BASED models — encode only, NO scaling
tree_num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    # No scaler — trees are scale-invariant
])
tree_nom_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='if_binary'))
])
tree_ord_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ordinal', OrdinalEncoder(categories=income_tax_order, handle_unknown='use_encoded_value', unknown_value=-1))
])
tree_preprocessor = ColumnTransformer(transformers=[
    ('num', tree_num_transformer, numerical_features),
    ('nom', tree_nom_transformer, nominal_cat),
    ('ord', tree_ord_transformer, ordinal_cat_income_tax),
], remainder='drop', verbose_feature_names_out=False)

print("✅ Dual preprocessing strategy configured.")
print("   scaled_preprocessor  → Logistic Regression, SVM, KNN, Naive Bayes")
print("   tree_preprocessor    → Decision Tree, Random Forest, GBM, Boosting models")

# ── Define models with their correct preprocessor ────────────────────────
# Each entry: (classifier, preprocessor_to_use)
model_registry = {
    # Linear / distance-based — benefit from scaling
    'Logistic Regression': (
        LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs',
                           class_weight='balanced', random_state=RANDOM_STATE),
        scaled_preprocessor
    ),
    'SVM': (
        SVC(probability=True, C=10.0, kernel='rbf', gamma='scale',
            class_weight='balanced', random_state=RANDOM_STATE),
        scaled_preprocessor
    ),
    'KNN': (
        KNeighborsClassifier(n_neighbors=9, weights='distance',
                             metric='euclidean', n_jobs=-1),
        scaled_preprocessor
    ),
    'Naive Bayes': (
        GaussianNB(),
        scaled_preprocessor
    ),
    # Tree-based — scale-invariant, benefit from raw feature values
    'Decision Tree': (
        DecisionTreeClassifier(max_depth=12, min_samples_split=10,
                               min_samples_leaf=5, class_weight='balanced',
                               random_state=RANDOM_STATE),
        tree_preprocessor
    ),
    'Random Forest': (
        RandomForestClassifier(n_estimators=400, max_depth=None,
                               min_samples_split=5, min_samples_leaf=2,
                               max_features='sqrt', class_weight='balanced',
                               random_state=RANDOM_STATE, n_jobs=-1),
        tree_preprocessor
    ),
    'Gradient Boosting': (
        GradientBoostingClassifier(n_estimators=400, learning_rate=0.05,
                                   max_depth=5, min_samples_split=10,
                                   min_samples_leaf=5, subsample=0.8,
                                   random_state=RANDOM_STATE),
        tree_preprocessor
    ),
    'AdaBoost': (
        AdaBoostClassifier(n_estimators=300, learning_rate=0.1,
                           random_state=RANDOM_STATE),
        tree_preprocessor
    ),
}

if HAS_XGB:
    model_registry['XGBoost'] = (
        XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            reg_alpha=0.1, reg_lambda=1.0,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            eval_metric='logloss', verbosity=0,
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        tree_preprocessor
    )
if HAS_LGBM:
    model_registry['LightGBM'] = (
        LGBMClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=-1,
            num_leaves=63, subsample=0.8, colsample_bytree=0.8,
            min_child_samples=20, reg_alpha=0.1, reg_lambda=0.1,
            class_weight='balanced', verbose=-1,
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        tree_preprocessor
    )
if HAS_CATBOOST:
    model_registry['CatBoost'] = (
        CatBoostClassifier(
            iterations=400, learning_rate=0.05, depth=6,
            l2_leaf_reg=3, subsample=0.8,
            auto_class_weights='Balanced',
            random_state=RANDOM_STATE, verbose=0
        ),
        tree_preprocessor
    )

print(f"Total models to train: {len(model_registry)}")
for name, (clf, prep) in model_registry.items():
    print(f"  • {name:25s} → {'scaled' if prep is scaled_preprocessor else 'tree (unscaled)'}")

# ── Train & evaluate all models ─────────────────────────────────────────
results = []
trained_pipelines = {}

for name, (model, prep) in model_registry.items():
    print(f"Training {name}...", end=' ')

    pipe = Pipeline(steps=[
        ('preprocessor', prep),
        ('classifier', model)
    ])

    t_start = time.time()
    pipe.fit(X_train, y_train)
    train_time = time.time() - t_start

    t_start = time.time()
    y_pred = pipe.predict(X_test)
    pred_time = time.time() - t_start

    y_proba = pipe.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    ba   = balanced_accuracy_score(y_test, y_pred)
    roc  = roc_auc_score(y_test, y_proba) if y_proba is not None else None
    prep_type = 'Scaled' if prep is scaled_preprocessor else 'Tree'

    results.append({
        'Model': name,
        'Preprocessor': prep_type,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1 Score': f1,
        'ROC AUC': roc,
        'Balanced Accuracy': ba,
        'Train Time (s)': round(train_time, 3),
        'Predict Time (s)': round(pred_time, 4),
    })

    trained_pipelines[name] = pipe
    print(f"✅  Acc={acc:.4f}  F1={f1:.4f}  ROC={roc:.4f}  [{prep_type}]" if roc else f"✅  Acc={acc:.4f}  F1={f1:.4f}  [{prep_type}]")

results_df = pd.DataFrame(results).sort_values('F1 Score', ascending=False).reset_index(drop=True)
print("\n✅ All models trained.")

# ── Display results table ───────────────────────────────────────────────
results_df.style.background_gradient(
    subset=['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC', 'Balanced Accuracy'],
    cmap='Greens'
).format(precision=4)

def plot_model_evaluation(name, pipeline, X_test, y_test, palette=PALETTE_BINARY):
    """Generate confusion matrix, ROC, and PR curves for a single model."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline.named_steps['classifier'], 'predict_proba') else None

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Rejected', 'Approved'], yticklabels=['Rejected', 'Approved'])
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    axes[0].set_title(f'{name} — Confusion Matrix')

    # ROC Curve
    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = roc_auc_score(y_test, y_proba)
        axes[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {auc_val:.4f}')
        axes[1].plot([0, 1], [0, 1], 'k--', lw=1)
        axes[1].set_title(f'{name} — ROC Curve')
        axes[1].set_xlabel('False Positive Rate')
        axes[1].set_ylabel('True Positive Rate')
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, 'No probability output', ha='center', va='center')
        axes[1].set_title(f'{name} — ROC Curve (N/A)')

    # Precision-Recall Curve
    if y_proba is not None:
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)
        axes[2].plot(rec, prec, color='purple', lw=2, label=f'AP = {ap:.4f}')
        axes[2].set_title(f'{name} — Precision-Recall Curve')
        axes[2].set_xlabel('Recall')
        axes[2].set_ylabel('Precision')
        axes[2].legend()
    else:
        axes[2].text(0.5, 0.5, 'No probability output', ha='center', va='center')
        axes[2].set_title(f'{name} — PR Curve (N/A)')

    plt.tight_layout()
    plt.savefig(f'fig_eval_{name.lower().replace(" ", "_")}.png', bbox_inches='tight')
    plt.show()

    # Classification Report
    print(f"\n{'='*60}")
    print(f"Classification Report — {name}")
    print('='*60)
    print(classification_report(y_test, y_pred, target_names=['Rejected', 'Approved']))

for name, pipe in trained_pipelines.items():
    plot_model_evaluation(name, pipe, X_test, y_test)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_results = []

for name, pipe in trained_pipelines.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='f1', n_jobs=-1)
    cv_results.append({
        'Model': name,
        'Mean F1': scores.mean(),
        'Std F1': scores.std(),
        'Min F1': scores.min(),
        'Max F1': scores.max(),
        'Variance': scores.var(),
    })
    print(f"{name:25s}  Mean F1={scores.mean():.4f} ± {scores.std():.4f}")

cv_df = pd.DataFrame(cv_results).sort_values('Mean F1', ascending=False).reset_index(drop=True)

# ── Visualise CV results ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))
ax.barh(cv_df['Model'], cv_df['Mean F1'], xerr=cv_df['Std F1'],
        color='steelblue', edgecolor='white', capsize=3)
ax.set_xlabel('Mean F1 Score (5-Fold CV)')
ax.set_title('Cross-Validation Performance Comparison')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig('fig_cv_comparison.png', bbox_inches='tight')
plt.show()

cv_df.style.background_gradient(subset=['Mean F1'], cmap='Greens').format(precision=4)

# ── Identify best model ─────────────────────────────────────────────────
best_model_name = results_df.iloc[0]['Model']
print(f"🏆 Best baseline model: {best_model_name}")
print(f"   Baseline F1: {results_df.iloc[0]['F1 Score']:.4f}")
print(f"   Baseline ROC AUC: {results_df.iloc[0]['ROC AUC']:.4f}")

# ── Define parameter grids for common top models ────────────────────────
param_grids = {
    'Random Forest': {
        'classifier__n_estimators': [100, 200, 400, 600],
        'classifier__max_depth': [None, 10, 20, 30, 50],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__min_samples_leaf': [1, 2, 4],
        'classifier__max_features': ['sqrt', 'log2', None],
    },
    'Gradient Boosting': {
        'classifier__n_estimators': [100, 200, 400],
        'classifier__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'classifier__max_depth': [3, 5, 7, 10],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__subsample': [0.7, 0.8, 0.9, 1.0],
    },
    'XGBoost': {
        'classifier__n_estimators': [100, 200, 400, 600],
        'classifier__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'classifier__max_depth': [3, 5, 7, 10],
        'classifier__subsample': [0.7, 0.8, 0.9, 1.0],
        'classifier__colsample_bytree': [0.6, 0.8, 1.0],
        'classifier__reg_alpha': [0, 0.01, 0.1],
        'classifier__reg_lambda': [0.5, 1.0, 2.0],
    },
    'LightGBM': {
        'classifier__n_estimators': [100, 200, 400, 600],
        'classifier__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'classifier__max_depth': [-1, 5, 10, 20],
        'classifier__num_leaves': [31, 63, 127],
        'classifier__subsample': [0.7, 0.8, 0.9, 1.0],
        'classifier__colsample_bytree': [0.6, 0.8, 1.0],
        'classifier__reg_alpha': [0, 0.01, 0.1],
        'classifier__reg_lambda': [0, 0.1, 1.0],
    },
    'CatBoost': {
        'classifier__iterations': [200, 400, 600],
        'classifier__learning_rate': [0.01, 0.05, 0.1],
        'classifier__depth': [4, 6, 8, 10],
        'classifier__l2_leaf_reg': [1, 3, 5, 7],
        'classifier__subsample': [0.7, 0.8, 0.9],
    },
    'Logistic Regression': {
        'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100],
        'classifier__penalty': ['l1', 'l2'],
        'classifier__solver': ['liblinear', 'saga'],
    },
    'SVM': {
        'classifier__C': [0.1, 1, 10, 100],
        'classifier__kernel': ['rbf', 'poly'],
        'classifier__gamma': ['scale', 'auto'],
    },
    'Decision Tree': {
        'classifier__max_depth': [None, 5, 10, 20, 30],
        'classifier__min_samples_split': [2, 5, 10, 20],
        'classifier__min_samples_leaf': [1, 2, 4, 8],
        'classifier__criterion': ['gini', 'entropy'],
    },
    'KNN': {
        'classifier__n_neighbors': [3, 5, 7, 9, 11, 15],
        'classifier__weights': ['uniform', 'distance'],
        'classifier__metric': ['euclidean', 'manhattan'],
    },
    'AdaBoost': {
        'classifier__n_estimators': [50, 100, 200, 400],
        'classifier__learning_rate': [0.01, 0.05, 0.1, 0.5, 1.0],
    },
    'Naive Bayes': {
        'classifier__var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6, 1e-5],
    },
}

if best_model_name in param_grids:
    search_params = param_grids[best_model_name]
    print(f"\nSearch space for {best_model_name}:")
    for k, v in search_params.items():
        print(f"  {k}: {v}")
else:
    search_params = {}
    print(f"No predefined param grid for {best_model_name}. Skipping tuning.")

# ── RandomizedSearchCV ──────────────────────────────────────────────────
if search_params:
    best_base_pipe = trained_pipelines[best_model_name]

    random_search = RandomizedSearchCV(
        estimator=best_base_pipe,
        param_distributions=search_params,
        n_iter=60,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring='f1',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        return_train_score=True,
    )

    print(f"Starting RandomizedSearchCV for {best_model_name}...")
    random_search.fit(X_train, y_train)

    print(f"\n🏆 Best F1 (CV): {random_search.best_score_:.4f}")
    print(f"Best Parameters:")
    for k, v in random_search.best_params_.items():
        print(f"  {k}: {v}")

    tuned_pipeline = random_search.best_estimator_
else:
    tuned_pipeline = trained_pipelines[best_model_name]
    print("Using baseline model (no tuning params available).")

# ── Final predictions ───────────────────────────────────────────────────
y_pred_final = tuned_pipeline.predict(X_test)
y_proba_final = tuned_pipeline.predict_proba(X_test)[:, 1]

final_metrics = {
    'Accuracy': accuracy_score(y_test, y_pred_final),
    'Precision': precision_score(y_test, y_pred_final),
    'Recall': recall_score(y_test, y_pred_final),
    'F1 Score': f1_score(y_test, y_pred_final),
    'ROC AUC': roc_auc_score(y_test, y_proba_final),
    'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred_final),
    'Matthews Corr Coef': matthews_corrcoef(y_test, y_pred_final),
    'Cohen Kappa': cohen_kappa_score(y_test, y_pred_final),
}

print(f"\n{'='*60}")
print(f"  FINAL MODEL PERFORMANCE — {best_model_name} (Tuned)")
print(f"{'='*60}")
for metric, value in final_metrics.items():
    print(f"  {metric:25s}: {value:.4f}")
print(f"{'='*60}")

# ── Final Confusion Matrix & Curves ─────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_final)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Rejected', 'Approved'], yticklabels=['Rejected', 'Approved'])
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')
axes[0].set_title(f'Final Model — Confusion Matrix')

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba_final)
axes[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {final_metrics["ROC AUC"]:.4f}')
axes[1].plot([0, 1], [0, 1], 'k--', lw=1)
axes[1].set_title('Final Model — ROC Curve')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].legend()

# Precision-Recall Curve
prec, rec, _ = precision_recall_curve(y_test, y_proba_final)
ap = average_precision_score(y_test, y_proba_final)
axes[2].plot(rec, prec, color='purple', lw=2, label=f'AP = {ap:.4f}')
axes[2].set_title('Final Model — Precision-Recall Curve')
axes[2].set_xlabel('Recall')
axes[2].set_ylabel('Precision')
axes[2].legend()

plt.tight_layout()
plt.savefig('fig_final_model_evaluation.png', bbox_inches='tight')
plt.show()

print(f"\n{classification_report(y_test, y_pred_final, target_names=['Rejected', 'Approved'])}")

# ── Get feature names after preprocessing ───────────────────────────────
tuned_pipeline.named_steps['preprocessor'].fit(X_train)
feature_names = tuned_pipeline.named_steps['preprocessor'].get_feature_names_out()
print(f"Total features after preprocessing: {len(feature_names)}")

# ── Model-based Feature Importance ──────────────────────────────────────
classifier = tuned_pipeline.named_steps['classifier']
if hasattr(classifier, 'feature_importances_'):
    importances = classifier.feature_importances_
    fi_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, max(8, len(fi_df) * 0.3)))
    top_n = min(25, len(fi_df))
    top_fi = fi_df.head(top_n)
    ax.barh(top_fi['Feature'], top_fi['Importance'], color='steelblue', edgecolor='white')
    ax.invert_yaxis()
    ax.set_title(f'Top {top_n} Feature Importances — {best_model_name}')
    ax.set_xlabel('Importance')
    plt.tight_layout()
    plt.savefig('fig_feature_importance.png', bbox_inches='tight')
    plt.show()

    print("\nTop 10 Features:")
    print(fi_df.head(10).to_string(index=False))
else:
    print("Model does not have built-in feature_importances_. Using permutation importance instead.")

# ── Permutation Importance ──────────────────────────────────────────────
from sklearn.inspection import permutation_importance

X_test_transformed = tuned_pipeline.named_steps['preprocessor'].transform(X_test)

perm_result = permutation_importance(
    classifier, X_test_transformed, y_test,
    n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1, scoring='f1'
)

perm_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance Mean': perm_result.importances_mean,
    'Importance Std': perm_result.importances_std,
}).sort_values('Importance Mean', ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(10, max(8, min(25, len(perm_df)) * 0.3)))
top_n = min(25, len(perm_df))
top_perm = perm_df.head(top_n)
ax.barh(top_perm['Feature'], top_perm['Importance Mean'],
        xerr=top_perm['Importance Std'], color='coral', edgecolor='white', capsize=3)
ax.invert_yaxis()
ax.set_title(f'Top {top_n} Permutation Importances — {best_model_name}')
ax.set_xlabel('Mean Decrease in F1')
plt.tight_layout()
plt.savefig('fig_permutation_importance.png', bbox_inches='tight')
plt.show()

print("\nTop 10 Permutation Importances:")
print(perm_df.head(10).to_string(index=False))

# ── SHAP Analysis ──────────────────────────────────────────────────────
if HAS_SHAP:
    print("Computing SHAP values (this may take a moment)...")
    X_test_df = pd.DataFrame(X_test_transformed, columns=feature_names)
    sample_size = min(500, len(X_test_df))
    X_shap = X_test_df.sample(sample_size, random_state=RANDOM_STATE)

    try:
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(X_shap)

        # Handle binary classification output
        if isinstance(shap_values, list):
            shap_vals = shap_values[1]
        else:
            shap_vals = shap_values

        # Summary plot
        fig, ax = plt.subplots(figsize=(12, 8))
        shap.summary_plot(shap_vals, X_shap, feature_names=feature_names,
                          show=False, max_display=20)
        plt.title(f'SHAP Summary — {best_model_name}', fontsize=14)
        plt.tight_layout()
        plt.savefig('fig_shap_summary.png', bbox_inches='tight')
        plt.show()

        # Bar plot
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_vals, X_shap, feature_names=feature_names,
                          plot_type='bar', show=False, max_display=20)
        plt.title(f'SHAP Feature Importance — {best_model_name}', fontsize=14)
        plt.tight_layout()
        plt.savefig('fig_shap_bar.png', bbox_inches='tight')
        plt.show()

        print("✅ SHAP analysis complete.")
    except Exception as e:
        print(f"⚠️ SHAP TreeExplainer failed: {e}")
        print("Falling back to KernelExplainer on a small sample...")
        try:
            bg = shap.sample(X_shap, min(50, len(X_shap)))
            explainer = shap.KernelExplainer(classifier.predict_proba, bg)
            shap_values = explainer.shap_values(X_shap.iloc[:100], nsamples=100)
            shap_vals = shap_values[1] if isinstance(shap_values, list) else shap_values
            shap.summary_plot(shap_vals, X_shap.iloc[:100],
                              feature_names=feature_names, show=False, max_display=20)
            plt.title(f'SHAP Summary (Kernel) — {best_model_name}', fontsize=14)
            plt.tight_layout()
            plt.savefig('fig_shap_summary.png', bbox_inches='tight')
            plt.show()
        except Exception as e2:
            print(f"⚠️ KernelExplainer also failed: {e2}")
else:
    print("⚠️ SHAP not installed. Skipping SHAP analysis.")

# ── Identify misclassified cases ────────────────────────────────────────
X_test_with_pred = X_test.copy()
X_test_with_pred['y_true'] = y_test.values
X_test_with_pred['y_pred'] = y_pred_final
X_test_with_pred['y_proba'] = y_proba_final
X_test_with_pred['correct'] = (X_test_with_pred['y_true'] == X_test_with_pred['y_pred'])

fp = X_test_with_pred[(X_test_with_pred['y_true'] == 0) & (X_test_with_pred['y_pred'] == 1)]
fn = X_test_with_pred[(X_test_with_pred['y_true'] == 1) & (X_test_with_pred['y_pred'] == 0)]

print(f"False Positives (incorrectly approved): {len(fp)}")
print(f"False Negatives (incorrectly rejected): {len(fn)}")
print(f"Total misclassified: {len(fp) + len(fn)} / {len(X_test)} ({(len(fp)+len(fn))/len(X_test)*100:.2f}%)")

# ── Analyse borderline predictions ──────────────────────────────────────
borderline = X_test_with_pred[(X_test_with_pred['y_proba'] > 0.4) & (X_test_with_pred['y_proba'] < 0.6)]
print(f"Borderline predictions (probability 0.4-0.6): {len(borderline)} ({len(borderline)/len(X_test)*100:.1f}%)")
print(f"  Correctly classified: {borderline['correct'].sum()}")
print(f"  Misclassified:        {(~borderline['correct']).sum()}")

# ── Compare misclassified vs correctly classified ───────────────────────
compare_cols = [c for c in numerical_features if c in X_test_with_pred.columns]
misclassified_stats = X_test_with_pred[~X_test_with_pred['correct']][compare_cols].describe().T
correct_stats = X_test_with_pred[X_test_with_pred['correct']][compare_cols].describe().T

comparison = pd.DataFrame({
    'Correct Mean': correct_stats['mean'],
    'Misclassified Mean': misclassified_stats['mean'],
    'Difference': (misclassified_stats['mean'] - correct_stats['mean']).round(4),
}).sort_values('Difference', key=abs, ascending=False)
comparison.head(10)

# ── Final comparison table ──────────────────────────────────────────────
ranking = results_df.copy()
ranking['CV Mean F1'] = ranking['Model'].map(
    dict(zip(cv_df['Model'], cv_df['Mean F1']))
)
ranking = ranking.sort_values('F1 Score', ascending=False).reset_index(drop=True)
ranking.index += 1
ranking.index.name = 'Rank'

ranking.style.background_gradient(
    subset=['Accuracy', 'F1 Score', 'ROC AUC', 'Balanced Accuracy', 'CV Mean F1'],
    cmap='Greens'
).format(precision=4)

# ── Visual comparison ───────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

metrics_to_plot = ['Accuracy', 'F1 Score', 'ROC AUC', 'Balanced Accuracy']
for ax, metric in zip(axes.flatten(), metrics_to_plot):
    sorted_df = ranking.sort_values(metric, ascending=True)
    colors = ['gold' if m == best_model_name else 'steelblue' for m in sorted_df['Model']]
    ax.barh(sorted_df['Model'], sorted_df[metric], color=colors, edgecolor='white')
    ax.set_title(metric)
    ax.set_xlim(0, 1)

plt.suptitle('Model Comparison Dashboard', fontsize=16)
plt.tight_layout()
plt.savefig('fig_model_comparison.png', bbox_inches='tight')
plt.show()

# ── Highlight key models ────────────────────────────────────────────────
best_f1_model = ranking.loc[ranking['F1 Score'].idxmax(), 'Model']
fastest_model = ranking.loc[ranking['Train Time (s)'].idxmin(), 'Model']
most_balanced = ranking.loc[ranking['Balanced Accuracy'].idxmax(), 'Model']

print("🏆 Model Rankings Summary:")
print(f"  Best F1 Score      : {best_f1_model}")
print(f"  Fastest to Train   : {fastest_model}")
print(f"  Most Balanced      : {most_balanced}")
print(f"  Most Interpretable : Logistic Regression / Decision Tree")
print(f"\n📌 Production Recommendation: {best_model_name} (tuned)")

# ── Export Production Pipeline ──────────────────────────────────────────
EXPORT_DIR = Path('model_export')
EXPORT_DIR.mkdir(exist_ok=True)

# Save the full pipeline (preprocessor + classifier)
model_path = EXPORT_DIR / 'loan_approval_pipeline.joblib'
joblib.dump(tuned_pipeline, model_path)
print(f"✅ Production pipeline saved to: {model_path}")
print(f"   File size: {os.path.getsize(model_path) / 1024:.1f} KB")

# Save metadata
metadata = {
    'model_name': best_model_name,
    'random_state': RANDOM_STATE,
    'training_samples': int(len(X_train)),
    'test_samples': int(len(X_test)),
    'metrics': {k: round(v, 4) for k, v in final_metrics.items()},
    'feature_columns': X.columns.tolist(),
    'target_encoding': target_map,
    'dataset': DATA_PATH,
}
meta_path = EXPORT_DIR / 'model_metadata.json'
with open(meta_path, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"✅ Model metadata saved to: {meta_path}")

# ── Demonstrate Production Inference ────────────────────────────────────
print("\n" + "="*60)
print("  PRODUCTION INFERENCE DEMO")
print("="*60)

# Load the saved pipeline
loaded_pipeline = joblib.load(model_path)

# Take a random test sample
sample = X_test.sample(1, random_state=RANDOM_STATE)
true_label = y_test.loc[sample.index].values[0]

prediction = loaded_pipeline.predict(sample)[0]
probability = loaded_pipeline.predict_proba(sample)[0]

print(f"\n  Sample Applicant:")
for col in sample.columns:
    print(f"    {col}: {sample[col].values[0]}")

print(f"\n  True Label   : {'APPROVED' if true_label == 1 else 'REJECTED'}")
print(f"  Prediction   : {'APPROVED' if prediction == 1 else 'REJECTED'}")
print(f"  P(Rejected)  : {probability[0]:.4f}")
print(f"  P(Approved)  : {probability[1]:.4f}")
print(f"\n✅ Pipeline is fully portable — load with joblib and call .predict()")

# ── 1. Income vs Total Expenditures Validation ──────────────────────────

# Calculate Total Monthly Expenditures
df_clean['TOTAL_MONTHLY_EXPENDITURES'] = df_clean['FIXED_MONTHLY_COMMITMENTS'] + df_clean['AVERAGE_VARIABLE_MONTHLY_EXPENSES']

# Find records where Monthly Income < Total Monthly Expenditures
exp_exceeds_income = df_clean[df_clean['MONTHLY_INCOME'] < df_clean['TOTAL_MONTHLY_EXPENDITURES']]

print(f"Validation 1: Records where Monthly Income < Total Monthly Expenditures")
print(f"Total count: {len(exp_exceeds_income)} out of {len(df_clean)} ({(len(exp_exceeds_income)/len(df_clean))*100:.2f}%)")

if len(exp_exceeds_income) > 0:
    display(exp_exceeds_income[['MONTHLY_INCOME', 'FIXED_MONTHLY_COMMITMENTS', 'AVERAGE_VARIABLE_MONTHLY_EXPENSES', 'TOTAL_MONTHLY_EXPENDITURES']].head())

# ── 2. Income vs Total Liabilities Validation ───────────────────────────

# Find records where Monthly Income > Total Liabilities
income_exceeds_liab = df_clean[df_clean['MONTHLY_INCOME'] > df_clean['TOTAL_LIABILITIES']]

print(f"\nValidation 2: Records where Monthly Income > Total Liabilities")
print(f"Total count: {len(income_exceeds_liab)} out of {len(df_clean)} ({(len(income_exceeds_liab)/len(df_clean))*100:.2f}%)")

if len(income_exceeds_liab) > 0:
    display(income_exceeds_liab[['MONTHLY_INCOME', 'TOTAL_LIABILITIES', 'LOAN_PURPOSE']].head())

