import torch
from train import ClassifierModel,load_existing_model
from transformers import AutoTokenizer
from utils import get_category_maps

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = load_existing_model().to(DEVICE)
(category_to_id,id_to_category) = get_category_maps()

def predict_category(text):
    

    global model
    global id_to_category
    
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
  
    
    
    encoded = tokenizer(
        text,
        padding = "max_length",
        truncation=True,
        max_length = 64,
        return_tensors="pt"
    )
    
    
    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)
    
    
    
    model.eval()
    
    with torch.no_grad():
        logits = model(input_ids,attention_mask)
        
        pred_id = logits.argmax(dim=1).item()
        
       
       
        
        print(f"Predicted Class is: {id_to_category[pred_id]} ")
        
    
    
        
while True:
    text = input(">> ")
    
    predict_category(text)






