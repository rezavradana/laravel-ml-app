# train_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QTabWidget, QTextEdit
import warnings
warnings.filterwarnings('ignore')

# Set style untuk visualisasi yang lebih menarik
plt.style.use('seaborn-v0_8')

excel_file_path = "labelencodingexcel.xlsx"

def load_and_preprocess_data(excel_file_path, sheet_name='label encoding'):
    """
    Memuat dan memproses data dari file Excel
    
    Parameters:
    excel_file_path (str): Path lengkap ke file Excel
    sheet_name (str): Nama sheet yang berisi data
    """
    print(f"📂 Loading data from: {excel_file_path}")
    print(f"📊 Sheet name: {sheet_name}")
    
    # Baca file Excel
    df = pd.read_excel(excel_file_path, sheet_name=sheet_name)
    
    from sklearn.impute import SimpleImputer
    
    # ✅ SOLUSI: Treat 5 sebagai missing value
    df['Pendidikan'] = df['Pendidikan'].replace(5, np.nan)
    
    print(f"📊 Missing values setelah konversi: {df['Pendidikan'].isna().sum()}")
    
    # Impute dengan strategi yang tepat
    if df['Pendidikan'].isna().any():
        # Impute dengan modus (nilai paling umum)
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
    
    # Rename columns
    for new_col, original_col in feature_mapping.items():
        if original_col in df.columns:
            df[new_col] = df[original_col]
        else:
            print(f"⚠️  Warning: Column {original_col} not found in Excel")
    
    return df[list(feature_mapping.keys())]

def create_visualizations(model, X_test, y_test, y_pred, feature_importance, available_features):
    """
    Membuat visualisasi untuk feature importance, confusion matrix, dan classification report
    """
    # 1. Feature Importance Plot
    fig1, ax1 = plt.subplots(figsize=(10, 8))
    features = list(feature_importance.keys())
    importances = list(feature_importance.values())
    
    # Sort features by importance
    sorted_idx = np.argsort(importances)
    features = [features[i] for i in sorted_idx]
    importances = [importances[i] for i in sorted_idx]
    
    y_pos = np.arange(len(features))
    bars = ax1.barh(y_pos, importances, align='center', color='skyblue')
    ax1.barh(y_pos, importances, align='center', color='skyblue')
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(features)
    ax1.set_xlabel('Importance')
    ax1.set_title('Feature Importance')
    plt.tight_layout()

    for i, (v, bar) in enumerate(zip(importances, bars)):
        ax1.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2, 
            f'{v:.4f}', 
            ha='left', va='center', fontweight='bold')
    
    ax1.set_xlim(0, max(importances) * 1.1)
    plt.tight_layout()
    
    # 2. Confusion Matrix
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2)
    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('Actual')
    ax2.set_title('Confusion Matrix')
    ax2.xaxis.set_ticklabels(['Miskin', 'Tidak Miskin'])
    ax2.yaxis.set_ticklabels(['Miskin', 'Tidak Miskin'])
    plt.tight_layout()
    
    # 3. Classification Report as text (will be shown in GUI)
    report = classification_report(y_test, y_pred, target_names=['Miskin', 'Tidak Miskin'])
    
    return fig1, fig2, report

class ResultsWindow(QMainWindow):
    def __init__(self, fig1, fig2, report, model_info):
        super().__init__()
        self.setWindowTitle("Model Training Results")
        self.setGeometry(100, 100, 1200, 800)
        
        # Create central widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Create tab widget
        tab_widget = QTabWidget()
        layout.addWidget(tab_widget)
        
        # Tab 1: Feature Importance
        tab1 = QWidget()
        tab1_layout = QVBoxLayout(tab1)
        canvas1 = FigureCanvas(fig1)
        tab1_layout.addWidget(canvas1)
        tab_widget.addTab(tab1, "Feature Importance")
        
        # Tab 2: Confusion Matrix
        tab2 = QWidget()
        tab2_layout = QVBoxLayout(tab2)
        canvas2 = FigureCanvas(fig2)
        tab2_layout.addWidget(canvas2)
        tab_widget.addTab(tab2, "Confusion Matrix")
        
        # Tab 3: Classification Report
        tab3 = QWidget()
        tab3_layout = QVBoxLayout(tab3)
        text_edit = QTextEdit()
        text_edit.setPlainText(report)
        tab3_layout.addWidget(text_edit)
        tab_widget.addTab(tab3, "Classification Report")
        
        # Tab 4: Model Info
        tab4 = QWidget()
        tab4_layout = QVBoxLayout(tab4)
        info_text = QTextEdit()
        info_text.setPlainText(
            f"Model Information:\n"
            f"Accuracy: {model_info['accuracy']:.4f}\n"
            f"Training Samples: {model_info['training_samples']}\n"
            f"Test Samples: {model_info['test_samples']}\n"
            f"Features: {', '.join(model_info['features'])}\n"
            f"Model saved at: {model_info['model_path']}"
        )
        tab4_layout.addWidget(info_text)
        tab_widget.addTab(tab4, "Model Info")

def train_model_from_excel(excel_file_path, sheet_name='label encoding', model_save_path='poverty_model.pkl'):
    """
    Melatih model Random Forest dari file Excel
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
    
    # Pastikan semua features ada
    available_features = [f for f in features if f in df.columns]
    missing_features = [f for f in features if f not in df.columns]
    
    if missing_features:
        print(f"⚠️  Missing features: {missing_features}")
    
    if 'Kelas_Label' not in df.columns:
        raise ValueError("❌ Target column 'Kelas_Label' not found")
    
    X = df[available_features]
    y = df['Kelas_Label']
    
    print(f"🎯 Training data: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"📊 Class distribution: {pd.Series(y).value_counts().to_dict()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        criterion='entropy',
        class_weight='balanced',
        max_depth=10,
        min_samples_split=5
    )
    
    model.fit(X_train, y_train)
    
    # Evaluasi
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Feature importance
    feature_importance = dict(zip(available_features, model.feature_importances_))
    
    # Simpan model
    joblib.dump(model, model_save_path)
    
    # Info model
    model_info = {
        'accuracy': float(accuracy),
        'features': available_features,
        'feature_importance': feature_importance,
        'training_samples': len(X_train),
        'test_samples': len(X_test),
        'classes': ['Miskin', 'Tidak Miskin'],
        'model_path': os.path.abspath(model_save_path)
    }
    
    print("\n" + "="*50)
    print("✅ MODEL TRAINING COMPLETED")
    print("="*50)
    print(f"📈 Akurasi: {accuracy:.4f}")
    print(f"🔧 Jumlah fitur: {len(available_features)}")
    print(f"📦 Jumlah sampel training: {len(X_train)}")
    print(f"🧪 Jumlah sampel testing: {len(X_test)}")
    print(f"💾 Model disimpan di: {os.path.abspath(model_save_path)}")
    
    print("\n🏆 Feature Importance:")
    for feature, importance in sorted(feature_importance.items(), key=lambda x: x[1], reverse=True):
        print(f"  {feature}: {importance:.4f}")
    
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Miskin', 'Tidak Miskin']))
    
    # Buat visualisasi
    fig1, fig2, report_text = create_visualizations(model, X_test, y_test, y_pred, feature_importance, available_features)
    
    # Tampilkan visualisasi di GUI
    app = QApplication(sys.argv)
    window = ResultsWindow(fig1, fig2, report_text, model_info)
    window.show()
    sys.exit(app.exec_())
    
    return model_info

if __name__ == "__main__":
    # === KONFIGURASI PATH ANDA ===
    excel_file_path = r"C:\xampp\htdocs\projek-skripsi\python-ml\createModel\labelencodingexcel.xlsx"
    sheet_name = "label encoding"
    model_save_path = "poverty_model_excel.pkl"
    # =============================
    
    print("🔍 Checking file existence...")
    if not os.path.exists(excel_file_path):
        print(f"❌ File not found: {excel_file_path}")
        print("💡 Please check the file path and try again.")
        exit()
    
    print("✅ File found! Starting training...")
    
    try:
        # Train model
        model_info = train_model_from_excel(
            excel_file_path=excel_file_path,
            sheet_name=sheet_name,
            model_save_path=model_save_path
        )
        
        # Simpan info model
        with open('model_info.json', 'w', encoding='utf-8') as f:
            json.dump(model_info, f, indent=2, ensure_ascii=False)
        
        print("\n🎉 Model training completed successfully!")
        print("📋 Model info saved to: model_info.json")
        
    except Exception as e:
        print(f"❌ Error during training: {e}")
        import traceback
        traceback.print_exc()