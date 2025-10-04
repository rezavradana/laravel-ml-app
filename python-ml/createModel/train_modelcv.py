# train_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import joblib
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style untuk visualisasi
plt.style.use('seaborn-v0_8')

def load_and_preprocess_data(excel_file_path, sheet_name='label encoding'):
    """
    Memuat dan memproses data dari file Excel
    """
    print(f"📂 Loading data from: {excel_file_path}")
    print(f"📊 Sheet name: {sheet_name}")
    
    # Baca file Excel
    df = pd.read_excel(excel_file_path, sheet_name=sheet_name)
    
    from sklearn.impute import SimpleImputer
    
    # ✅ Treat 5 sebagai missing value
    df['Pendidikan'] = df['Pendidikan'].replace(5, np.nan)
    
    print(f"📊 Missing values setelah konversi: {df['Pendidikan'].isna().sum()}")
    
    if df['Pendidikan'].isna().any():
        imputer = SimpleImputer(strategy='most_frequent')
        df['Pendidikan'] = imputer.fit_transform(df[['Pendidikan']])
        print("✅ Missing values telah diimpute")
    
    # Definisikan mapping kolom
    feature_mapping = {
        'Penghasilan': 'Penghasilan',
        'Pendidikan': 'Pendidikan',
        'Dinding': 'Dinding rumah',
        'Lantai': 'Lantai Rumah',
        'Atap': 'Atap Rumah',
        'Listrik': 'Penerangan',
        'Luas_lantai_rumah': 'Luas lantai',
        'Air_Minum': 'Air minum',
        'Makanan': 'Pengeluaran makanan',
        'Kesehatan': 'Kesehatan',
        'Pakaian': 'Pakaian',
        'Kelas_Label': 'Kelas/label'
    }
    
    for new_col, original_col in feature_mapping.items():
        if original_col in df.columns:
            df[new_col] = df[original_col]
        else:
            print(f"⚠️ Warning: Column {original_col} not found in Excel")
    
    return df[list(feature_mapping.keys())]

def train_model_with_custom_split(excel_file_path, sheet_name='label encoding', 
                                model_save_path='poverty_model_cv.pkl', 
                                test_size=0.2, n_splits=5):
    """
    ✅ VERSI BERSIH: Melatih model dengan custom split ratio untuk setiap fold
    """
    
    # Load dan preprocess data
    df = load_and_preprocess_data(excel_file_path, sheet_name)
    if df.empty:
        raise ValueError("❌ Tidak ada data valid setelah preprocessing")
    
    # Definisikan features dan target
    features = [
        'Penghasilan', 'Pendidikan', 'Dinding', 'Lantai', 'Atap', 
        'Listrik', 'Luas_lantai_rumah', 'Air_Minum', 'Makanan', 
        'Kesehatan', 'Pakaian'
    ]
    available_features = [f for f in features if f in df.columns]
    X = df[available_features]
    y = df['Kelas_Label']
    
    total_samples = len(X)
    print(f"🎯 Total samples: {total_samples}")
    print(f"🔧 Custom test_size untuk setiap fold: {test_size}")
    print(f"🔧 Number of folds: {n_splits}")
    
    # Model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        criterion='entropy',
        class_weight='balanced',
        max_depth=10,
        min_samples_split=5
    )
    
    # StratifiedShuffleSplit untuk custom ratio
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=42)
    fold_results = []
    all_accuracies = []
    
    print("\n📊 CUSTOM SPLIT CROSS-VALIDATION RESULTS:")
    print("=" * 60)
    
    for fold, (train_idx, test_idx) in enumerate(sss.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        print(f"\n🔹 Fold {fold} - Split Ratio: {1-test_size:.1f}/{test_size:.1f}")
        print(f"   Training samples: {len(X_train)}")
        print(f"   Test samples: {len(X_test)}")
        
        # Train model
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        all_accuracies.append(acc)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"   Accuracy : {acc:.4f}")
        print(f"   Precision: {prec:.4f}")
        print(f"   Recall   : {rec:.4f}")
        print(f"   F1-score : {f1:.4f}")
        
        fold_results.append({
            'Fold': fold,
            'Train_Size': len(X_train),
            'Test_Size': len(X_test),
            'Accuracy': acc,
            'Precision': precision_score(y_test, y_pred, average='weighted'),
            'Recall': recall_score(y_test, y_pred, average='weighted'),
            'F1-score': f1_score(y_test, y_pred, average='weighted')
        })
    
    # 📊 DEBUG: Tampilkan semua accuracy values
    print(f"\n🔍 DEBUG - All accuracies: {all_accuracies}")
    print(f"🔍 DEBUG - Calculated mean: {np.mean(all_accuracies):.4f}")
    print(f"🔍 DEBUG - Calculated std: {np.std(all_accuracies):.4f}")

    # 📊 Buat DataFrame ringkasan
    results_df = pd.DataFrame(fold_results)
    results_df.loc['Mean'] = results_df.mean(numeric_only=True)
    results_df.loc['Std'] = results_df.std(numeric_only=True)
    
    print("\n📊 RINGKASAN HASIL CROSS VALIDATION:")
    print(results_df.round(4))
    
    # ✅ FINAL MODEL: Latih dengan semua data
    model.fit(X, y)
    
    # Simpan model
    joblib.dump(model, model_save_path)
    
    # ✅ Kembalikan nilai yang KONSISTEN
    cv_mean_accuracy = results_df.loc['Mean', 'Accuracy']
    cv_std_accuracy = results_df.loc['Std', 'Accuracy']
    
    return {
        'fold_results': fold_results,
        'results_table': results_df.to_dict(),
        'cv_mean_accuracy': cv_mean_accuracy,  # ✅ Konsisten dengan tabel
        'cv_std_accuracy': cv_std_accuracy,    # ✅ Konsisten dengan tabel
        'test_size': test_size,
        'n_splits': n_splits,
        'total_samples': total_samples,
        'features': available_features,
        'model_path': os.path.abspath(model_save_path),
        'debug_info': {  # ✅ Tambah info debugging
            'all_accuracies': all_accuracies,
            'calculated_mean': np.mean(all_accuracies),
            'calculated_std': np.std(all_accuracies)
        }
    }

if __name__ == "__main__":
    excel_file_path = r"C:\xampp\htdocs\projek-skripsi\python-ml\createModel\labelencodingexcel.xlsx"
    model_save_path = "poverty_model_cv.pkl"
    
    if not os.path.exists(excel_file_path):
        raise FileNotFoundError(f"❌ File not found: {excel_file_path}")
    
    model_info = train_model_with_custom_split(
        excel_file_path=excel_file_path,
        sheet_name="label encoding",
        model_save_path=model_save_path,
        test_size=0.4,
        n_splits=5
    )

    with open('model_info_cv.json', 'w', encoding='utf-8') as f:
        json.dump(model_info, f, indent=2, ensure_ascii=False)