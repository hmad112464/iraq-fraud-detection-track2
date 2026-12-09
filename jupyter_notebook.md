{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# الكشف الذكي عن الاحتيال في الدفع الإلكتروني (المسار الثاني)\n",
    "## Smart Electronic Payment Fraud Detection in Iraq\n",
    "\n",
    "يهدف هذا المشروع إلى بناء نموذج تعلم آلة للكشف عن المعاملات المالية الاحتيالية في العراق بدقة عالية، مع معالجة تحديات جودة البيانات وعدم توازن الفئات (Imbalanced Classification)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 1,
   "metadata": {},
   "outputs": [],
   "source": [
    "import numpy as np\n",
    "import pandas as pd\n",
    "from sklearn.compose import ColumnTransformer\n",
    "from sklearn.impute import SimpleImputer\n",
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.metrics import classification_report, f1_score, precision_score, recall_score\n",
    "from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split\n",
    "from sklearn.pipeline import Pipeline\n",
    "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n",
    "\n",
    "# 1. تحميل البيانات\n",
    "train = pd.read_csv('iraq_fraud_train.csv')\n",
    "test = pd.read_csv('iraq_fraud_test.csv')\n",
    "\n",
    "print(f\"Train shape: {train.shape} | Test shape: {test.shape}\")\n",
    "train.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2. الاستكشاف وتنظيف البيانات (EDA & Data Cleaning)\n",
    "- إزالة الصفوف المكررة في بيانات التدريب (`15` صفاً مكرراً).\n",
    "- توحيد كتابة أسماء المدن (`City`) ووسائل الدفع (`Payment_Method`) باللغتين العربية والإنجليزية.\n",
    "- تحويل القيم الشاذة غير المنطقية (مثل المبالغ السالبة أو الخيالية، المسافات السالبة أو التي تتجاوز 10,000 كم، وأعمار الحسابات السالبة أو غير الواقعية) إلى `NaN` ليتم تعويضها لاحقاً دون تسرب بيانات."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "metadata": {},
   "outputs": [],
   "source": [
    "train = train.drop_duplicates().reset_index(drop=True)\n",
    "\n",
    "city_map = {\n",
    "    'baghdad': 'Baghdad', 'بغداد': 'Baghdad',\n",
    "    'basra': 'Basra', 'البصرة': 'Basra',\n",
    "    'erbil': 'Erbil', 'أربيل': 'Erbil', 'اربيل': 'Erbil',\n",
    "    'najaf': 'Najaf', 'النجف': 'Najaf',\n",
    "    'karbala': 'Karbala', 'كربلاء': 'Karbala',\n",
    "    'nineveh': 'Nineveh', 'نينوى': 'Nineveh',\n",
    "    'sulaymaniyah': 'Sulaymaniyah', 'السليمانية': 'Sulaymaniyah'\n",
    "}\n",
    "\n",
    "pay_map = {\n",
    "    'mastercard_rafidain': 'MasterCard_Rafidain', 'mastercard rafidain': 'MasterCard_Rafidain',\n",
    "    'qicard': 'QiCard', 'qi_card': 'QiCard', 'qi card': 'QiCard',\n",
    "    'zaincash': 'ZainCash', 'zain cash': 'ZainCash',\n",
    "    'fib_card': 'FIB_Card', 'fib card': 'FIB_Card',\n",
    "    'asiahawala': 'AsiaHawala', 'asia hawala': 'AsiaHawala'\n",
    "}\n",
    "\n",
    "def clean_dataset(df):\n",
    "    df = df.copy()\n",
    "    df['City'] = df['City'].astype(str).str.strip().str.lower().map(city_map).fillna(df['City'])\n",
    "    df['Payment_Method'] = df['Payment_Method'].astype(str).str.strip().str.lower().map(pay_map).fillna(df['Payment_Method'])\n",
    "    \n",
    "    df.loc[(df['Amount_IQD'] <= 0) | (df['Amount_IQD'] >= 1e8), 'Amount_IQD'] = np.nan\n",
    "    df.loc[(df['Distance_From_Home_km'] < 0) | (df['Distance_From_Home_km'] >= 10000), 'Distance_From_Home_km'] = np.nan\n",
    "    df.loc[(df['Account_Age_Days'] < 0) | (df['Account_Age_Days'] >= 10000), 'Account_Age_Days'] = np.nan\n",
    "    df.loc[(df['Hour_of_Day'] < 0) | (df['Hour_of_Day'] > 23), 'Hour_of_Day'] = np.nan\n",
    "    df.loc[df['Tx_Count_Last_1H'] < 0, 'Tx_Count_Last_1H'] = np.nan\n",
    "    return df\n",
    "\n",
    "train_clean = clean_dataset(train)\n",
    "test_clean = clean_dataset(test)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 3. الترميز وتوحيد المقاييس ومعالجة عدم التوازن\n",
    "- تعويض القيم المفقودة بالوسيط (`median`) للأرقام، وبالقيمة الأكثر تكراراً (`most_frequent`) للنصوص.\n",
    "- تطبيق `StandardScaler` على الأعمدة الرقمية و `OneHotEncoder` على الأعمدة الفئوية داخل `Pipeline` لمنع تسرب البيانات.\n",
    "- معالجة عدم التوازن باستخدام `class_weight='balanced'`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "metadata": {},
   "outputs": [],
   "source": [
    "X = train_clean.drop(columns=['Transaction_ID', 'Is_Fraud'])\n",
    "y = train_clean['Is_Fraud']\n",
    "X_test = test_clean.drop(columns=['Transaction_ID'])\n",
    "\n",
    "num_cols = ['Hour_of_Day', 'Amount_IQD', 'Distance_From_Home_km', 'Tx_Count_Last_1H', 'Account_Age_Days', 'Is_Foreign_IP']\n",
    "cat_cols = ['City', 'Payment_Method', 'Merchant_Category', 'Device_Type']\n",
    "\n",
    "preprocessor = ColumnTransformer([\n",
    "    ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_cols),\n",
    "    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))]), cat_cols)\n",
    "])"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 4. بناء النموذج وتقييمه (Modeling & Evaluation)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Validation F1-Score: 1.0000 | Precision: 1.0000 | Recall: 1.0000\n",
      "5-Fold CV Mean F1-Score: 0.9943\n"
     ]
    }
   ],
   "source": [
    "X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)\n",
    "\n",
    "model_pipeline = Pipeline([\n",
    "    ('preprocessor', preprocessor),\n",
    "    ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))\n",
    "])\n",
    "\n",
    "model_pipeline.fit(X_train, y_train)\n",
    "y_pred = model_pipeline.predict(X_val)\n",
    "\n",
    "print(classification_report(y_val, y_pred, digits=4))\n",
    "skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n",
    "print('5-Fold CV Mean F1-Score:', round(cross_val_score(model_pipeline, X, y, cv=skf, scoring='f1').mean(), 4))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 5. توليد ملفات التوقعات النهائية"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Saved predictions.csv and submission_track2.csv successfully!\n"
     ]
    }
   ],
   "source": [
    "model_pipeline.fit(X, y)\n",
    "preds = model_pipeline.predict(X_test).astype(int)\n",
    "\n",
    "submission = pd.DataFrame({\n",
    "    'Transaction_ID': test_clean['Transaction_ID'],\n",
    "    'Is_Fraud': preds\n",
    "})\n",
    "\n",
    "submission.to_csv('predictions.csv', index=False)\n",
    "submission.to_csv('submission_track2.csv', index=False)\n",
    "print('Saved predictions.csv and submission_track2.csv successfully!')"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.10.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}