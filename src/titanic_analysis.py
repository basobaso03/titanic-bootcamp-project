"""
Titanic Survival Prediction — Advanced Data Science Project
Bootcamp Capstone | Advanced Logistic Regression Pipeline
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, precision_score, recall_score, f1_score
)

warnings.filterwarnings('ignore')

# Paths
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'titanic.csv')
IMG_DIR   = os.path.join(BASE_DIR, 'images')
os.makedirs(IMG_DIR, exist_ok=True)

# Chart styling
sns.set_theme(style='darkgrid', palette='muted')
plt.rcParams.update({
    'figure.facecolor': '#1e1e2e',
    'axes.facecolor':   '#1e1e2e',
    'text.color':       'white',
    'axes.labelcolor':  'white',
    'xtick.color':      'white',
    'ytick.color':      'white',
    'axes.titlecolor':  'white',
    'grid.color':       '#3a3a5c',
})


# 1. Load Data
print("[1/6] Loading dataset ...")
df = pd.read_csv(DATA_PATH)
print(f"      Shape: {df.shape}  |  Columns: {list(df.columns)}")
print(f"      Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")


# 2. Preprocessing & Feature Engineering
print("\n[2/6] Preprocessing & Feature Engineering ...")

# Drop irrelevant or high-null columns
cols_to_drop = [c for c in ['Cabin', 'Ticket', 'PassengerId'] if c in df.columns]
df.drop(columns=cols_to_drop, inplace=True)

# Fill missing Age using grouped median (Pclass x Sex) instead of global mean
df['Age'] = df.groupby(['Pclass', 'Sex'])['Age'].transform(
    lambda x: x.fillna(x.median())
)
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill missing Embarked with the most common port
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Extract passenger title from Name using regex
df['Title'] = df['Name'].str.extract(r',\s*([^\.]+)\.', expand=False).str.strip()
rare_titles = df['Title'].value_counts()
rare_titles = rare_titles[rare_titles < 10].index.tolist()
df['Title'] = df['Title'].replace(rare_titles, 'Other')
print(f"      Title counts:\n{df['Title'].value_counts().to_string()}")

# Create FamilySize and categorise into groups
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['Family_Group'] = pd.cut(
    df['FamilySize'],
    bins=[0, 1, 4, 100],
    labels=['Alone', 'Small', 'Large']
)

# One-Hot Encode all categorical features
df = pd.get_dummies(df, columns=['Sex', 'Embarked', 'Title', 'Family_Group'], drop_first=False)

# Log-transform Fare to reduce the impact of extreme outliers
df['Fare'] = np.log1p(df['Fare'])

df.drop(columns=['Name'], inplace=True)
print(f"      Final columns ({len(df.columns)}): {list(df.columns)}")


# 3. Visualizations
print("\n[3/6] Generating visualizations ...")

raw = pd.read_csv(DATA_PATH)
PALETTE_2 = ['#e05c97', '#5c9de0']

# Bar chart: Survival rate by Sex
fig, ax = plt.subplots(figsize=(8, 5))
survival_sex = raw.groupby('Sex')['Survived'].mean().reset_index()
bars = ax.bar(survival_sex['Sex'], survival_sex['Survived'],
              color=PALETTE_2, width=0.5, edgecolor='white', linewidth=0.8)
for bar, val in zip(bars, survival_sex['Survived']):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
            f'{val:.1%}', ha='center', va='bottom', fontsize=13, color='white', fontweight='bold')
ax.set_title('Survival Rate by Sex', fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel('Sex', fontsize=12)
ax.set_ylabel('Survival Rate', fontsize=12)
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
fig.tight_layout()
path_a = os.path.join(IMG_DIR, '01_survival_by_sex.png')
fig.savefig(path_a, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close(fig)
print(f"      Saved: {path_a}")

# Histogram: Age distribution
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(raw['Age'].dropna(), bins=35, color='#7b5ea7', edgecolor='white',
        linewidth=0.5, alpha=0.9)
ax.axvline(raw['Age'].median(), color='#f0c040', linestyle='--', linewidth=2,
           label=f'Median: {raw["Age"].median():.1f}')
ax.axvline(raw['Age'].mean(), color='#e05c7a', linestyle='-.', linewidth=2,
           label=f'Mean:   {raw["Age"].mean():.1f}')
ax.set_title('Age Distribution of Passengers', fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel('Age', fontsize=12)
ax.set_ylabel('Number of Passengers', fontsize=12)
ax.legend(fontsize=11, facecolor='#2a2a4a', edgecolor='white', labelcolor='white')
fig.tight_layout()
path_b = os.path.join(IMG_DIR, '02_age_distribution.png')
fig.savefig(path_b, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close(fig)
print(f"      Saved: {path_b}")

# Box plot: Fare distribution by Pclass
# Cap Y-axis at 200 so all three classes are clearly readable.
# 1st class has extreme outliers (up to £512) that would otherwise flatten the chart.
fig, ax = plt.subplots(figsize=(9, 5))
pclass_order  = [1, 2, 3]
pclass_labels = ['1st Class', '2nd Class', '3rd Class']
data_by_class = [raw[raw['Pclass'] == p]['Fare'].dropna() for p in pclass_order]
bp = ax.boxplot(data_by_class, patch_artist=True, notch=True,
                medianprops=dict(color='white', linewidth=2.5))
box_colors = ['#ffd700', '#c0c0c0', '#cd7f32']
for patch, color in zip(bp['boxes'], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
for whisker in bp['whiskers']:
    whisker.set(color='#aaaaaa', linewidth=1.5)
for cap in bp['caps']:
    cap.set(color='#aaaaaa', linewidth=1.5)
for flier in bp['fliers']:
    flier.set(marker='o', color='#ff6b6b', alpha=0.5, markersize=4)
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(pclass_labels, fontsize=12)
ax.set_ylim(0, 200)
ax.text(0.99, 0.97, 'Note: 1st class outliers above £200 not shown',
        transform=ax.transAxes, ha='right', va='top',
        fontsize=9, color='#aaaaaa', style='italic')
ax.set_title('Fare Distribution by Passenger Class', fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel('Passenger Class', fontsize=12)
ax.set_ylabel('Fare (£)', fontsize=12)
fig.tight_layout()
path_c = os.path.join(IMG_DIR, '03_fare_by_pclass.png')
fig.savefig(path_c, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close(fig)
print(f"      Saved: {path_c}")


# 4. Prepare features and train model
print("\n[4/6] Preparing features and training model ...")

y = df['Survived']
X = df.drop(columns=['Survived']).astype(float)

# Normalise continuous features for Logistic Regression
scaler = StandardScaler()
continuous_cols = [c for c in ['Age', 'Fare'] if c in X.columns]
X[continuous_cols] = scaler.fit_transform(X[continuous_cols])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"      Train size: {len(X_train)}  |  Test size: {len(X_test)}")

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)


# 5. Evaluation
print("\n[5/6] Evaluating model ...")

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)
cm   = confusion_matrix(y_test, y_pred)

print(f"\n  Accuracy  : {acc:.4f}")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  F1-Score  : {f1:.4f}")
print(f"\n  Classification Report:\n{classification_report(y_test, y_pred, target_names=['Not Survived', 'Survived'])}")

# Confusion Matrix heatmap
fig, ax = plt.subplots(figsize=(7, 6))
labels = ['Not Survived', 'Survived']
sns.heatmap(
    cm, annot=True, fmt='d', cmap='coolwarm',
    xticklabels=labels, yticklabels=labels,
    linewidths=0.5, linecolor='#3a3a5c',
    annot_kws={'size': 18, 'weight': 'bold', 'color': 'white'},
    ax=ax
)
ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel('Predicted Label', fontsize=12)
ax.set_ylabel('True Label', fontsize=12)
fig.tight_layout()
path_d = os.path.join(IMG_DIR, '04_confusion_matrix.png')
fig.savefig(path_d, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close(fig)
print(f"\n      Saved: {path_d}")


# 6. Final summary
print("\n[6/6] All done!")
print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
print(f"  Precision : {prec:.4f}  ({prec*100:.2f}%)")
print(f"  Recall    : {rec:.4f}  ({rec*100:.2f}%)")
print(f"  F1        : {f1:.4f}  ({f1*100:.2f}%)")
print(f"\n  Images saved to: {IMG_DIR}")
