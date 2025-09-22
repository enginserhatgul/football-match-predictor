import pandas as pd

def feature_engineering(df):
    # Check if the required columns exist
    required_columns = {"Gols_home", "Gols_away"}
    if not required_columns.issubset(df.columns):
        raise KeyError(f"❌ Error: Missing expected columns: {required_columns - set(df.columns)}")

    # Create the match_result column
    df['match_result'] = df.apply(lambda row: 1 if row['Gols_home'] > row['Gols_away'] 
                                  else (-1 if row['Gols_home'] < row['Gols_away'] else 0), axis=1)
    
    return df

