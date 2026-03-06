import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve, average_precision_score
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# Set style for better looking plots
plt.style.use('default')
sns.set_palette("husl")

print("Loading and preparing data...")

# Load data
data = pd.read_csv('data.csv')
df = pd.DataFrame(data)

print(f"Dataset shape: {df.shape}")
print(f"Class distribution:\n{df['Class'].value_counts()}")

# Basic preprocessing
df_processed = df.copy()
numeric_cols = df_processed.select_dtypes(include=['number']).columns
categorical_cols = df_processed.select_dtypes(include=['object']).columns

# Handle missing values
imputer_numeric = SimpleImputer(strategy='median')
df_processed[numeric_cols] = imputer_numeric.fit_transform(df_processed[numeric_cols])

imputer_categorical = SimpleImputer(strategy='most_frequent')
df_processed[categorical_cols] = imputer_categorical.fit_transform(df_processed[categorical_cols])

# Encode target
le_target = LabelEncoder()
df_processed['Class'] = le_target.fit_transform(df_processed['Class'])

# Separate features and target
X = df_processed.drop('Class', axis=1)
y = df_processed['Class']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# Feature selection
print("Performing feature selection...")
selector_f = SelectKBest(score_func=f_classif, k=10)
X_f = selector_f.fit_transform(X_scaled, y)
top_f = X_scaled.columns[selector_f.get_support()].tolist()

mi_scores = mutual_info_classif(X_scaled, y, random_state=42)
top_mi = X_scaled.columns[mi_scores.argsort()[-10:]].tolist()

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_scaled, y)
top_rf = X_scaled.columns[rf.feature_importances_.argsort()[-10:]].tolist()

combined_features = list(set(top_f + top_mi + top_rf))
X_final = X_scaled[combined_features]

print(f"Selected {len(combined_features)} features")

# Apply SMOTE
print("Applying SMOTE...")
smote = SMOTE(random_state=42, k_neighbors=3)
X_smote, y_smote = smote.fit_resample(X_final, y)

class_weights = dict(zip(np.unique(y), len(y) / (len(np.unique(y)) * np.bincount(y))))

print(f"Original dataset: {dict(zip(*np.unique(y, return_counts=True)))}")
print(f"After SMOTE: {dict(zip(*np.unique(y_smote, return_counts=True)))}")

# Create ensemble
ensemble = VotingClassifier(
    estimators=[
        ('rf', RandomForestClassifier(n_estimators=200, max_depth=15, class_weight=class_weights, random_state=42, n_jobs=-1)),
        ('gb', GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)),
        ('ada', AdaBoostClassifier(n_estimators=200, learning_rate=0.05, random_state=42))
    ],
    voting='soft'
)

print("Creating comprehensive visualizations...")

# Set up the figure for multiple plots
fig = plt.figure(figsize=(20, 16))
fig.suptitle('Machine Learning Project: Toxicity Prediction - Comprehensive Analysis', fontsize=16, fontweight='bold')

# 1. Class Distribution (Original)
plt.subplot(3, 4, 1)
class_counts = df['Class'].value_counts()
colors = ['lightblue', 'lightcoral']
wedges, texts, autotexts = plt.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%', 
                                    colors=colors, startangle=90)
plt.title('Original Class Distribution', fontweight='bold')

# 2. Class Distribution After SMOTE
plt.subplot(3, 4, 2)
smote_counts = pd.Series(y_smote).value_counts()
wedges, texts, autotexts = plt.pie(smote_counts.values, labels=['Non-Toxic', 'Toxic'], autopct='%1.1f%%', 
                                    colors=colors, startangle=90)
plt.title('Class Distribution After SMOTE', fontweight='bold')

# 3. Feature Distribution (sample)
plt.subplot(3, 4, 3)
sample_feature = combined_features[0]
sns.histplot(data=df, x=sample_feature, hue='Class', kde=True, alpha=0.7)
plt.title(f'Distribution of {sample_feature[:10]}...', fontweight='bold')
plt.xlabel('')

# 4. Correlation Heatmap (top features)
plt.subplot(3, 4, 4)
top_features_df = X_final[combined_features[:10]]
corr_matrix = top_features_df.corr()
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0, cbar=True)
plt.title('Feature Correlation Matrix', fontweight='bold')
plt.xticks(rotation=45, ha='right')

# 5. Feature Importance
plt.subplot(3, 4, 5)
# Get feature importance from the random forest
feature_importance_dict = dict(zip(X_scaled.columns, rf.feature_importances_))
importance_df = pd.DataFrame({
    'Feature': combined_features,
    'Importance': [feature_importance_dict[f] for f in combined_features]
}).sort_values('Importance', ascending=True).tail(10)

plt.barh(importance_df['Feature'], importance_df['Importance'], color='skyblue')
plt.title('Top 10 Feature Importance', fontweight='bold')
plt.xlabel('Importance')

# 6. Cross-validation Results
plt.subplot(3, 4, 6)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
cv_results = cross_validate(ensemble, X_smote, y_smote, cv=skf, scoring=scoring, n_jobs=-1)

metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
values = [cv_results['test_accuracy'].mean(), cv_results['test_precision'].mean(), 
          cv_results['test_recall'].mean(), cv_results['test_f1'].mean(), 
          cv_results['test_roc_auc'].mean()]

bars = plt.bar(metrics, values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'])
plt.title('Model Performance Metrics', fontweight='bold')
plt.ylabel('Score')
plt.ylim(0, 1)
for bar, value in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

# 7. ROC Curve
plt.subplot(3, 4, 7)
from sklearn.model_selection import cross_val_predict
y_pred_proba = cross_val_predict(ensemble, X_smote, y_smote, cv=skf, method='predict_proba')[:, 1]
fpr, tpr, _ = roc_curve(y_smote, y_pred_proba)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve', fontweight='bold')
plt.legend(loc='lower right')

# 8. Precision-Recall Curve
plt.subplot(3, 4, 8)
precision, recall, _ = precision_recall_curve(y_smote, y_pred_proba)
avg_precision = average_precision_score(y_smote, y_pred_proba)
plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AP = {avg_precision:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve', fontweight='bold')
plt.legend(loc='lower left')

# 9. Confusion Matrix
plt.subplot(3, 4, 9)
y_pred = cross_val_predict(ensemble, X_smote, y_smote, cv=skf)
cm = confusion_matrix(y_smote, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, annot_kws={"size": 12, "weight": "bold"})
plt.title('Confusion Matrix', fontweight='bold')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.xticks([0.5, 1.5], ['Non-Toxic', 'Toxic'])
plt.yticks([0.5, 1.5], ['Non-Toxic', 'Toxic'])

# 10. Feature Distribution Comparison
plt.subplot(3, 4, 10)
feature_to_compare = combined_features[0] if combined_features else X_scaled.columns[0]
sns.boxplot(data=df, x='Class', y=feature_to_compare)
plt.title(f'{feature_to_compare[:10]}... by Class', fontweight='bold')
plt.ylabel('')

# 11. Dataset Statistics
plt.subplot(3, 4, 11)
stats_text = f"""Dataset Summary:
    
Samples: {df.shape[0]}
Features: {df.shape[1]-1}
Target: Toxicity

Original Classes:
Non-Toxic: {df['Class'].value_counts()['NonToxic']}
Toxic: {df['Class'].value_counts()['Toxic']}

After SMOTE:
Non-Toxic: {smote_counts[0]}
Toxic: {smote_counts[1]}

Selected Features: {len(combined_features)}
Cross-validation: 5-fold
"""
plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, fontsize=10, 
         verticalalignment='top', fontfamily='monospace')
plt.axis('off')
plt.title('Dataset Information', fontweight='bold')

# 12. Model Comparison
plt.subplot(3, 4, 12)
models_to_compare = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
    'Ensemble': ensemble
}

model_scores = []
model_names = []
for name, model in models_to_compare.items():
    cv_scores = cross_validate(model, X_smote, y_smote, cv=skf, scoring='f1', n_jobs=-1)
    model_scores.append(cv_scores['test_score'].mean())
    model_names.append(name)

colors_bar = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
bars = plt.barh(model_names, model_scores, color=colors_bar)
plt.title('Model Comparison (F1 Score)', fontweight='bold')
plt.xlabel('F1 Score')
plt.xlim(0, 1)

# Add value labels on bars
for bar, score in zip(bars, model_scores):
    plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
             f'{score:.3f}', ha='left', va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('toxicity_prediction_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*60)
print("FINAL MODEL PERFORMANCE SUMMARY")
print("="*60)
print(f"Model: Ensemble (Random Forest + Gradient Boosting + AdaBoost)")
print(f"Dataset: {X_smote.shape[0]} samples, {X_smote.shape[1]} features")
print(f"Technique: SMOTE + Class Weighting + Cross-Validation")
print(f"\nPerformance Metrics:")
print(f"  Accuracy:  {cv_results['test_accuracy'].mean():.4f} (+/- {cv_results['test_accuracy'].std():.4f})")
print(f"  Precision: {cv_results['test_precision'].mean():.4f} (+/- {cv_results['test_precision'].std():.4f})")
print(f"  Recall:    {cv_results['test_recall'].mean():.4f} (+/- {cv_results['test_recall'].std():.4f})")
print(f"  F1 Score:  {cv_results['test_f1'].mean():.4f} (+/- {cv_results['test_f1'].std():.4f})")
print(f"  ROC-AUC:   {cv_results['test_roc_auc'].mean():.4f} (+/- {cv_results['test_roc_auc'].std():.4f})")
print(f"\nTop 5 Most Important Features:")
for i, (feature, importance) in enumerate(zip(importance_df['Feature'].tail(5), importance_df['Importance'].tail(5)), 1):
    print(f"  {i}. {feature}: {importance:.4f}")
print("="*60)
print("Visualization saved as 'toxicity_prediction_analysis.png'")
print("="*60)
