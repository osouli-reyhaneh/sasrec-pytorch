import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from model import SASRec

def load_data(filepath, max_len=50):
    df = pd.read_csv(filepath, sep='\t', names=['user_id', 'item_id', 'rating', 'timestamp'])
    df = df.sort_values(by=['user_id', 'timestamp'])
    
    unique_items = df['item_id'].unique()
    item_map = {item: idx + 1 for idx, item in enumerate(unique_items)}
    num_items = len(item_map)
    
    df['item_idx'] = df['item_id'].map(item_map)
    user_sequences = df.groupby('user_id')['item_idx'].apply(list).to_dict()
    
    train_data = []
    test_data = []
    
    for user_id, seq in user_sequences.items():
        if len(seq) < 3:
            continue
        
        # Chronological leave-one-out
        train_seq = seq[:-1]
        target_train = train_seq[-1]
        input_train = train_seq[:-1]
        
        # Pad input to max_len
        if len(input_train) > max_len:
            input_train = input_train[-max_len:]
        else:
            input_train = [0] * (max_len - len(input_train)) + input_train
            
        train_data.append((input_train, target_train))
        
        test_seq = seq[:-1]
        target_test = seq[-1]
        if len(test_seq) > max_len:
            test_seq = test_seq[-max_len:]
        else:
            test_seq = [0] * (max_len - len(test_seq)) + test_seq
            
        test_data.append((test_seq, target_test))
        
    return train_data, test_data, num_items

def evaluate(model, test_data, device, k=10):
    model.eval()
    hits = []
    ndcgs = []
    
    with torch.no_grad():
        for seq, target in test_data:
            input_tensor = torch.tensor([seq], dtype=torch.long, device=device)
            # Forward pass: shape [1, max_len, hidden_dim]
            reps = model(input_tensor)
            # Take the representation of the last position
            last_rep = reps[:, -1, :]
            scores = model.predict(last_rep).squeeze(0) # [num_items]
            
            _, topk_indices = torch.topk(scores, k=k)
            topk_items = (topk_indices + 1).cpu().numpy()
            
            if target in topk_items:
                hits.append(1.0)
                rank = np.where(topk_items == target)[0][0]
                ndcgs.append(1.0 / np.log2(rank + 2))
            else:
                hits.append(0.0)
                ndcgs.append(0.0)
                
    return np.mean(hits), np.mean(ndcgs)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    data_path = 'data/ml-100k/u.data'
    max_len = 50
    train_data, test_data, num_items = load_data(data_path, max_len=max_len)
    print(f'Total Items: {num_items} | Train Sessions: {len(train_data)} | Test Sessions: {len(test_data)}')
    
    model = SASRec(num_items=num_items, max_len=max_len, hidden_dim=64, num_heads=2, num_layers=2, dropout=0.2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.98))
    
    batch_size = 64
    epochs = 10
    
    print('\nStarting Training...')
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        indices = np.random.permutation(len(train_data))
        
        for i in range(0, len(train_data), batch_size):
            batch_indices = indices[i:i + batch_size]
            batch_inputs = [train_data[idx][0] for idx in batch_indices]
            batch_targets = [train_data[idx][1] - 1 for idx in batch_indices] # 0-indexed for CrossEntropy
            
            x_batch = torch.tensor(batch_inputs, dtype=torch.long, device=device)
            y_batch = torch.tensor(batch_targets, dtype=torch.long, device=device)
            
            optimizer.zero_grad()
            reps = model(x_batch) # [batch_size, max_len, hidden_dim]
            last_rep = reps[:, -1, :] # [batch_size, hidden_dim]
            logits = model.predict(last_rep) # [batch_size, num_items]
            
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * len(batch_inputs)
            
        avg_loss = total_loss / len(train_data)
        hit, ndcg = evaluate(model, test_data, device, k=10)
        print(f'Epoch {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.4f} | Hit@10: {hit:.4f} | NDCG@10: {ndcg:.4f}')
        
    print('\nTraining Complete.')

if __name__ == '__main__':
    main()
