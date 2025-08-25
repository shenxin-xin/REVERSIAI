import torch
from collections import deque
import pickle
from tqdm import tqdm 
import os
import board
from model import OthelloZeroNet
from ai_agent import AIAgent
from mcts_nn import state_to_tensor

def run_self_play(model: OthelloZeroNet, num_games: int, search_steps: int):
    
    ai = AIAgent(model=model, search_steps=search_steps)
    training_data = []
    
    # 显示总的游戏进度
    for _ in tqdm(range(num_games), desc="自我对弈进度"):
        current_board = board.Board()
        current_player = board.Player.Black
        history = deque(maxlen=3)
        
        # 临时存储当前 (s, pi, player)
        game_log = []

        # --- 游戏主循环 ---
        while not current_board.is_final():
            # 获取最佳动作和pi张量
            best_action, pi_tensor = ai.get_move(
                current_board=current_board,
                history=history,
                current_player=current_player,
                return_policy=True
            )
            
            # 记录数据
            s_t = state_to_tensor(current_board, history, current_player)
            game_log.append({'s': s_t, 'pi': pi_tensor, 'player': current_player})

            # 更新历史和棋盘
            history.append(current_board)
            current_board = best_action.board
            current_player = current_player.getop()

        # --- 游戏结束后，处理z值 ---
        black_score = current_board.count(board.Player.Black)
        white_score = current_board.count(board.Player.White)
        
        if black_score > white_score:
            winner = board.Player.Black
        elif white_score > black_score:
            winner = board.Player.White
        else:
            winner = None # 平局

        for data in game_log:
            z = 0
            if winner is not None:
                z = 1 if data['player'] == winner else -1
            
            training_data.append((data['s'], data['pi'], z))

    return training_data

if __name__ == '__main__':
   
    print("开始自我对弈以生成数据...")
    
    DATA_DIR = "data"
    os.makedirs(DATA_DIR, exist_ok=True) # 如果文件夹不存在，则创建它
    
    #使用一个随机模型
    initial_model = OthelloZeroNet()
    
    # 运行10局自我对弈
    generated_data = run_self_play(model=initial_model, num_games=10, search_steps=100)
    
    # 将生成的数据保存到data文件夹中 
    data_filename = "training_data_batch_1.pkl"
    save_path = os.path.join(DATA_DIR, data_filename)
    
    with open(save_path, "wb") as f:
        pickle.dump(generated_data, f)
        
    print(f"\n自我对弈完成！")
    print(f"共生成了 {len(generated_data)} 条训练数据。")
    print(f"数据已保存到 {save_path}")
