from pathlib import Path
import torch
from torch import nn
import numpy as np
from torch.utils.data import DataLoader,Dataset
from utils import get_data,PAD_ID,get_category_maps
import time
from transformers import AutoTokenizer,PreTrainedTokenizerBase
import os




class ClassifierModel(nn.Module):
    
    def __init__(self,vocab_size):
        super().__init__()
        
        
        
        
        
        
        self.embedding_dim = 256
        self.embedding = nn.Embedding(
            embedding_dim=self.embedding_dim,
            num_embeddings=vocab_size,
            padding_idx=PAD_ID
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(self.embedding_dim,128),
            nn.ReLU(),
            nn.Linear(128,len(category_to_id))
        )
        
    def forward(self,input_ids,attention_mask):
        
        x = self.embedding(input_ids)
        
        mask = attention_mask.unsqueeze(-1)
        
        x = x * mask
        
        summed = x.sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        
        sentence_vector = summed / lengths 
        
        logits = self.classifier(sentence_vector)
        return logits
    
    
    
    
        


        
class TextData(Dataset):
    
    def __init__(self,texts,categories,tokenizer : PreTrainedTokenizerBase,max_len=64):
        self.texts = texts
        self.categories = categories
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    
    def __getitem__(self,idx):
        
        text = str(self.texts[idx])
        
        encoded = self.tokenizer(
            text,
            padding = "max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors = "pt"
            )
        
        # Converted tokens for this item !
        input_ids= encoded["input_ids"].squeeze(0)
        
        attention_mask = encoded["attention_mask"].squeeze(0)
        
        
        y = torch.tensor(category_to_id[self.categories[idx]],dtype=torch.long) # convert cateogry to id so model can understand! 
        return input_ids, attention_mask,y
    
    

 

def save_model(model : ClassifierModel,vocab_size):
    
    
    save_dir_env = os.getenv("SAVE_DIR")

    if save_dir_env and Path(save_dir_env).exists():
        
        SAVE_DIR = Path(save_dir_env)
    else:
        SAVE_DIR = Path(".")

    SAVE_PATH = SAVE_DIR / "category_classifier.pt"

    
    torch.save({
        "model_state_dict": model.state_dict(),
        "vocab_size":vocab_size
        },SAVE_PATH)
    

    

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device: ",DEVICE)


(category_to_id,id_to_category) = get_category_maps()


def train() -> ClassifierModel:
    
    tokenizer : PreTrainedTokenizerBase = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    vocab_size = tokenizer.vocab_size
    
 
    
    (texts,categories) = get_data(type="train")
    
    
   
    
    
   
    
    train_dataset = TextData(texts,categories,tokenizer)

    train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=1024,
    shuffle=True,
    num_workers=2,
    pin_memory=True if DEVICE == "cuda" else False,
    persistent_workers=True
    )
    model = ClassifierModel(vocab_size).to(DEVICE)
    
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
    
    
    model.train()
    print("TRAINING START")

    EPOCHS = 5
    
    
    for epoch in range(EPOCHS):
        total_loss = 0
        for input_ids,attention_mask,y in train_loader:
            
            input_ids= input_ids.to(DEVICE,non_blocking = True)
            attention_mask = attention_mask.to(DEVICE,non_blocking=True)
            y = y.to(DEVICE,non_blocking = True)
            
            # reset previous weights
            optimizer.zero_grad()
            
            # FORWARD PASS
            logits = model(input_ids,attention_mask)
            
            # compute loss
            loss = loss_fn(logits,y)
            total_loss += loss.item()
            
            # BACKPROPOGATION
            loss.backward()
            
            # Update weights
            optimizer.step()
            
        print(f"Epoch: {epoch+1}/{EPOCHS} :: Avg Loss: {total_loss/len(train_loader):.4f}")
        
        
        
    save_model(model,vocab_size)
    print("Model Saved")
    
    print("Training Complete")
    
    return model
    


def test(model : ClassifierModel):
    
    tokenizer : PreTrainedTokenizerBase = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
    
    (texts,categories) = get_data(type="test")
    
    test_dataset = TextData(texts,categories,tokenizer)
    test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=1024,
    shuffle=True,
    num_workers=2,
    pin_memory=True if DEVICE == "cuda" else False,
    persistent_workers=True
    )
    
    
    total = 0
    correct_predictions = 0
    
    model.eval()
    
    with torch.no_grad():
        
        
       
       for input_ids,attention_mask,y in test_loader:
           
           input_ids= input_ids.to(DEVICE,non_blocking = True)
           attention_mask = attention_mask.to(DEVICE,non_blocking=True)
           y = y.to(DEVICE,non_blocking = True)
           
           logits = model(input_ids,attention_mask)
           
           
           predictions = logits.argmax(dim=1)
           
           total += y.size(0)
           correct_predictions += (y == predictions).sum().item()
    
    accurracy = (correct_predictions/total) * 100 
    print("::TESTING REPORT::")
    print(f"Correct Predictions: {correct_predictions}/{total} ")
    print("Accurracy: ",accurracy)
           
           
        
        
def load_existing_model() -> ClassifierModel:
    checkpoint = torch.load("category_classifier.pt",map_location=DEVICE)
        
    model = ClassifierModel(checkpoint["vocab_size" ]).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    return model


def main():
    model = None
    
    if Path("category_classifier.pt").is_file():
        print("Using existing model")
        
        model = load_existing_model()
        
    else:
        start = time.perf_counter()
        model = train()   
        print(f"Training Complete in {time.perf_counter()-start:.4f}")
        start = time.perf_counter()
        
    assert model is not None
    
    start = time.perf_counter()
    
    test(model)
    
    print(f"Testing Complete in {time.perf_counter()-start:.4f}")
    
  
if __name__ == "__main__":
    main()



