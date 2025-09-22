import os
import pandas as pd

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
            print(f"⚠️  Folder not found for league:{league} , skipping...")
            continue
        
        for file in os.listdir(league_path):
            if file.endswith(".csv"):
                file_path = os.path.join(league_path, file)
                df = pd.read_csv(file_path, encoding="utf-8", low_memory=False)
                df["league"] = league  # Add league name column
                df_list.append(df)
                
    full_df = pd.concat(df_list, ignore_index=True) if df_list else pd.DataFrame()
    return full_df
