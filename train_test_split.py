from sklearn.model_selection import train_test_split

def prepare_data(df):
    """
    Creates training and test datasets for the model.
    """
    X = df[['Gols_1T_home', 'Gols_1T_away', 'Gols_2T_home', 'Gols_2T_away']]
    y = df['match_result']
    
    if df.empty:
        raise ValueError("ERROR: Data could not be loaded! Please check the file path and column names.")
    
    return train_test_split(X, y, test_size=0.2, random_state=42)
