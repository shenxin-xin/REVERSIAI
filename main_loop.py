import torch
import os
import pickle

from model import OthelloZeroNet
from self_play import run_self_play
from train import train_network
from evaluate import evaluate_models

# 训练参数配置

class TrainingConfig:
   
    TOTAL_ITERATIONS = 50       # 总共进行多少次完整的训练迭代

    # 自我对弈 (self-play) 参数
    SELF_PLAY_GAMES = 100       # 每次迭代时，生成多少局自我对弈数据
    SP_SEARCH_STEPS = 400       # 自我对弈时，MCTS每步的搜索次数

    # 训练 (train) 参数
    TRAIN_EPOCHS = 10           # 每次迭代时，用数据训练多少个周期
    BATCH_SIZE = 64
    LEARNING_RATE = 0.0005
    WEIGHT_DECAY = 1e-4         # L2正则化系数c
    TRAIN_RATIO = 0.15          # 使用15%的数据进行训练
    TEST_RATIO = 0.10           # 使用10%的数据进行测试
    # 评估 (evaluate) 参数
    EVAL_GAMES = 50             # 每次评估时，新旧模型对战多少局
    EVAL_SEARCH_STEPS = 200     # 评估时，MCTS每步的搜索次数
    WIN_THRESHOLD = 0.55        # 新模型胜率阈值

    # 文件路径
    DATA_DIR = "data"
    MODELS_DIR = "models"
    BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pth")
    NEW_MODEL_PATH = os.path.join(MODELS_DIR, "new_model.pth")
    TRAINING_DATA_PATH = os.path.join(DATA_DIR, "training_data.pkl")


# 主训练循环

def main_training_loop():
    config = TrainingConfig()
    
    os.makedirs(config.DATA_DIR, exist_ok=True)
    os.makedirs(config.MODELS_DIR, exist_ok=True)

    # 最初模型
    initial_model_path = os.path.join(config.MODELS_DIR, "model_0.pth")
    if not os.path.exists(initial_model_path):
        print(f"创建一个随机权重的模型作为初始模型...")
        initial_model = OthelloZeroNet()
        torch.save(initial_model.state_dict(), initial_model_path)
        print(f"初始模型已保存到: {initial_model_path}")

    
    for i in range(1,config.TOTAL_ITERATIONS+1):
        print(f"\n{'='*20} iteration: {i} / {config.TOTAL_ITERATIONS} {'='*20}")

        # --- 自我对弈 ---
        model_now_path = os.path.join(config.MODELS_DIR, f"model_{i-1}.pth")
        print(f"\n--- [step1] 使用模型 '{os.path.basename(model_now_path)}' 进行自我对弈 ---")
        
        model_now = OthelloZeroNet()
        model_now.load_state_dict(torch.load(model_now_path))
        
        training_data = run_self_play(
            model=model_now,
            num_games=config.SELF_PLAY_GAMES,
            search_steps=config.SP_SEARCH_STEPS
        )
        
        # 保存这次生成的数据
        with open(config.TRAINING_DATA_PATH, "wb") as f:
            pickle.dump(training_data, f)
        print(f"自我对弈完成，共生成 {len(training_data)} 条数据。")

        # ---  训练 ---
        print(f"\n--- [step2]训练新模型: model_{i}.pth ---")
        
        new_model = train_network(
            model=model_now,
            training_data=training_data,
            epochs=config.TRAIN_EPOCHS,
            batch_size=config.BATCH_SIZE,
            learning_rate=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
            train_ratio=config.TRAIN_RATIO,
            test_ratio=config.TEST_RATIO
        )
        new_model_path = os.path.join(config.MODELS_DIR, f"model_{i}.pth")
        torch.save(new_model.state_dict(), new_model_path)
        print(f"新模型训练完成，已保存到: {new_model_path}")
        

    print(f"\n{'='*20} 全部 {config.TOTAL_ITERATIONS} 次训练迭代完成！ {'='*20}")
    print(f"所有模型世代已保存在 '{config.MODELS_DIR}' 文件夹中")
if __name__ == '__main__':
    main_training_loop()