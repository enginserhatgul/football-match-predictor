import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load and Clean Data
def load_data(data_path):
    selected_leagues = [
        "alemanha-bundesliga",
        "espanha-la-liga",
        "inglaterra-premier-league",
        "italia-serie-a",
        "franca-ligue-1",
        "brasil-serie-a"
    ]
    
    df_list = []
    for league in selected_leagues:
        league_path = os.path.join(data_path, league, "finalizado")
        if not os.path.exists(league_path):
            print(f"⚠️ Folder for {league} not found, skipping...")
            continue
        
        for file in os.listdir(league_path):
            if file.endswith(".csv"):
                file_path = os.path.join(league_path, file)
                df = pd.read_csv(file_path, encoding="utf-8", low_memory=False)
                df["league"] = league  # Add league name
                df_list.append(df)
                
    full_df = pd.concat(df_list, ignore_index=True) if df_list else pd.DataFrame()
    return full_df

# 2. Feature Engineering
def feature_engineering(df):
    # Check if required columns exist

    required_columns = {"Gols_home", "Gols_away"}
    if not required_columns.issubset(df.columns):
        raise KeyError(f"❌ Error: Missing expected columns: {required_columns - set(df.columns)}")

    # Create 'match_result' column
    df['match_result'] = df.apply(lambda row: 1 if row['Gols_home'] > row['Gols_away'] 
                                  else (-1 if row['Gols_home'] < row['Gols_away'] else 0), axis=1)
    
    # ✅ Debug: Was 'match_result' created?
    print(f"✔️ Feature engineering completed! DataFrame columns: {df.columns}")
    print(df[['Gols_home', 'Gols_away', 'match_result']].head())  # Show first 5 rows

    return df

# 3. Prepare Data for the Model
def prepare_data(df):
    print("🔍 Preparing data...")
    print(f"📊 DataFrame columns: {df.columns}")  # Show columns
    print(df.head())  # Show first 5 rows

    columns = ["Home", "Away", "Gols_home", "Gols_away", "Gols_1T_home", "Gols_1T_away", "Gols_2T_home", "Gols_2T_away", "match_result"]
    
    # Check if all columns are present
    missing_columns = set(columns) - set(df.columns)
    if missing_columns:
        raise KeyError(f"❌ Missing columns: {missing_columns}")

    df = df[columns]
    df = df.dropna(subset=["Home", "Away", "Gols_home", "Gols_away", "match_result"])  # Drop missing values

    X = df[['Gols_1T_home', 'Gols_1T_away', 'Gols_2T_home', 'Gols_2T_away']]
    y = df['match_result']

    print(f"✅ Data prepared! X shape: {X.shape}, y shape: {y.shape}")
    
    return train_test_split(X, y, test_size=0.2, random_state=42)


# 4. Train Classification Model
def train_classification_model(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

# 5. Evaluate the Model
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.2f}")
    print(classification_report(y_test, y_pred))

# Main Flow
if __name__ == "__main__":
    data_path = os.path.join(os.getcwd(), "raw")
    print(f"📂 Data path in use: {data_path}")
    
    df = load_data(data_path)
    print(f"🔍 Loaded data shape: {df.shape}")
    print(df.head())
    
    df = feature_engineering(df)
    X_train, X_test, y_train, y_test = prepare_data(df)
    model = train_classification_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)
    print("✅ Model successfully trained and evaluated!")