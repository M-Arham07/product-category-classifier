import pandas as pd
import json
import re
from pathlib import Path


PAD_ID = 0
UNK_ID = 1

global vocab
_CACHED_CLEANED_DF = None
vocab = {}
category_to_id = {}
id_to_category = {}



def clean_df(df: pd.DataFrame) -> pd.DataFrame:
        old_len = len(df)
        
        
        
        df["title"] = df["title"].apply(clean_text)
        
        
        # extract corresponding categories and clean them!!
        df["category_name"] = df["category_name"].apply(clean_text)
        
        # Drop all rows having title/category as nan or ""
        df = df.dropna(subset=["title", "category_name"])
        df = df[(df["title"].str.strip() != "") & (df["category_name"].str.strip() != "")]
        
        
        print(f"(clean_df): Removed {old_len-len(df)} bad rows")
        
        return df
        
        
    

def get_data(type : str):
    if type not in ["train","test","full"]:
        print("Invalid type for get_data!")
        raise ValueError()
    
    
    BASE_CSV_PATH = "titles_to_categories.csv"

    
    csv_path = BASE_CSV_PATH.replace(".csv","_cleaned.csv")
    
    if not Path(csv_path).is_file():
        print("Clean CSV not found ,will require Recleaning")
        csv_path = BASE_CSV_PATH
    else:
        print("Using cleaned CSV") 
        
    
    # Cache will only be maintained for cleaned DF!
    global _CACHED_CLEANED_DF

    if _CACHED_CLEANED_DF is None:
        print("Reading CSV from disk")
        df = pd.read_csv(csv_path)
        
        if "cleaned" in csv_path:
            _CACHED_CLEANED_DF = df
        
        print("Saved df to cache")
    else:
        print("Using cached DF!")
        
        df = _CACHED_CLEANED_DF
    

    assert df is not None
    
    # Clean now! (only clean if csv file doesnt included cleaned ! )
    
    titles = None
    categories = None
    
    if not "cleaned" in csv_path:

        df = clean_df(df)
       
        # Save the cleaned as csv!
        df.to_csv(BASE_CSV_PATH.replace(".csv","_cleaned.csv"))
        
        
        
    
        
    titles = df["title"]
    categories = df["category_name"]
    
    
    
    # If train , return first 80 percent of dataset, otherwise return last 20 percent
    
 
    
    if type == "train":
        num_rows = int(len(df) * 0.80)
        print(f"Sent training data: {num_rows}")
        return (titles.head(num_rows).tolist(),
                categories.head(num_rows).tolist())
    
    elif type == "test":
        # otherwise return last 20 percent (in case of test part!)
        num_rows = int(len(df) * 0.20)
        print(f"Sent testing data: {num_rows}")
        return (titles.tail(num_rows).tolist(),
                categories.tail(num_rows).tolist())
    
    # return full otherwise! 
    print("Sending full data!")
    return (titles.tolist(),categories.tolist())
    
   

   
def clean_text(text: str) -> str:
    # Convert to lower
    
    text = text.lower()
    # 1. Remove all punctuation marks
    text_no_punc = re.sub(r'[^\w\s]', '', text)
    
    # 2. Replace multiple spaces/whitespace with a single space, and strip edges
    cleaned_text = re.sub(r'\s+', ' ', text_no_punc).strip()
    
 
    return cleaned_text





        


def get_category_maps():
    
    # Give each unique category a unqiue idx (id)
    (texts,categories) = get_data(type="full")
    category_to_id = {cat:idx for idx,cat in enumerate(list(set(categories)))}
    
    id_to_category = {v:k for k,v in category_to_id.items()}
    
    return (category_to_id,id_to_category)







