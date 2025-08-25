import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pickle
from tqdm import tqdm
import os 
import random
from sklearn.model_selection import train_test_split
from model import OthelloZeroNet

def train_network(model: OthelloZeroNet, training_data, epochs: int, batch_size: int, 
                  learning_rate: float, weight_decay: float, 
                  train_ratio: float, test_ratio: float):
   
    
    random.shuffle(training_data)
    total_samples = len(training_data)
    
    train_subset = training_data[:int(total_samples * train_ratio)]
    test_subset = training_data[int(total_samples * train_ratio) : int(total_samples * train_ratio) + int(total_samples * test_ratio)]
    

    s_train, pi_train, z_train = zip(*train_subset)
    train_states_tensor = torch.stack(s_train)
    train_pis_tensor = torch.stack(pi_train)
    train_zs_tensor = torch.tensor(z_train, dtype=torch.float32).view(-1, 1)
    train_dataset = TensorDataset(train_states_tensor, train_pis_tensor, train_zs_tensor)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    s_test, pi_test, z_test = zip(*test_subset)
    test_states_tensor = torch.stack(s_test)
    test_pis_tensor = torch.stack(pi_test)
    test_zs_tensor = torch.tensor(z_test, dtype=torch.float32).view(-1, 1)
    test_dataset = TensorDataset(test_states_tensor, test_pis_tensor, test_zs_tensor)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    #  定义优化器和损失函数 
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    value_loss_fn = nn.MSELoss()
    policy_loss_fn = nn.CrossEntropyLoss()

    # 训练循环
    for epoch in range(epochs):
        # 训练阶段 
        model.train() 
        total_train_loss = 0
        train_progress = tqdm(train_dataloader, desc=f"epoch {epoch+1}/{epochs}")
        for s, pi, z in train_progress:
            policy_logits, value_pred = model(s)
            value_loss = value_loss_fn(value_pred, z)
            policy_loss = policy_loss_fn(policy_logits, pi)
            loss = value_loss + policy_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
            train_progress.set_postfix(loss=f"{loss.item():.4f}")
        
        avg_train_loss = total_train_loss / len(train_dataloader)

        # 测试阶段
        model.eval() 
        total_test_loss = 0
        with torch.no_grad(): 
            for s, pi, z in test_dataloader:
                policy_logits, value_pred = model(s)
                value_loss = value_loss_fn(value_pred, z)
                policy_loss = policy_loss_fn(policy_logits, pi)
                loss = value_loss + policy_loss
                total_test_loss += loss.item()
        
        avg_test_loss = total_test_loss / len(test_dataloader)
        
        print(f"epoch {epoch+1} finished | train loss: {avg_train_loss:.4f} | test loss: {avg_test_loss:.4f}")

    return model

if __name__ == '__main__':
    # --- 这是一个独立运行此文件的示例 ---
    print("开始训练网络...")
    
    MODELS_DIR = "models"
    DATA_DIR = "data"
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    model_path = os.path.join(MODELS_DIR, "best_model.pth")
    try:
        network = OthelloZeroNet()
        network.load_state_dict(torch.load(model_path))
    except FileNotFoundError:
        network = OthelloZeroNet()

    data_path = os.path.join(DATA_DIR, "training_data_batch_1.pkl")
    try:
        with open(data_path, "rb") as f:
            data = pickle.load(f)
    except FileNotFoundError:
        print(f"错误：找不到训练数据文件 {data_path}。请先运行 self_play.py。")
        exit()

    # --- 调用修改后的训练函数 ---
    trained_model = train_network(
        model=network,
        training_data=data,
        epochs=5,
        batch_size=32,
        learning_rate=0.001,
        weight_decay=1e-4,
        train_ratio=0.15, 
        test_ratio=0.10   
    )
