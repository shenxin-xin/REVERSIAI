import torch
from collections import deque
from tqdm import tqdm
import os
import board
from model import OthelloZeroNet
from ai_agent import AIAgent

def evaluate_models(old_model_path: str, new_model_path: str, num_games: int, search_steps: int, win_threshold: float):
    """
    win_threshold: 替换模型的胜率阈值
    """

    try:
        old_net = OthelloZeroNet()
        old_net.load_state_dict(torch.load(old_model_path))
        old_ai = AIAgent(model=old_net, search_steps=search_steps)
        print(f"成功加载旧模型: {old_model_path}")
    except FileNotFoundError:
        print(f"错误：找不到旧模型 {old_model_path}。无法进行评估。")
        return False

    new_net = OthelloZeroNet()
    new_net.load_state_dict(torch.load(new_model_path))
    new_ai = AIAgent(model=new_net, search_steps=search_steps)
    print(f"成功加载新模型: {new_model_path}")
    
    # --- 进行比赛 ---
    new_model_wins = 0
    
    progress_bar = tqdm(range(num_games), desc="模型评估对战")
    for i in progress_bar:
        # 为了公平，轮流执黑白棋
        if i % 2 == 0:
            players = {board.Player.Black: new_ai, board.Player.White: old_ai}
            
        else:
            players = {board.Player.Black: old_ai, board.Player.White: new_ai}
            

        current_board = board.Board()
        current_player = board.Player.Black
        history = deque(maxlen=3)

        while not current_board.is_final():
            ai_to_move = players[current_player]
            action = ai_to_move.get_move(current_board, history, current_player, return_policy=False)
            
            history.append(current_board)
            current_board = action.board
            current_player = current_player.getop()

        # 统计胜负
        black_score = current_board.count(board.Player.Black)
        white_score = current_board.count(board.Player.White)
        
        if black_score != white_score:
            winner = board.Player.Black if black_score > white_score else board.Player.White
            if players[winner] == new_ai:
                new_model_wins += 1
        
        progress_bar.set_postfix(new_model_wins=f"{new_model_wins}/{i+1}")
    
    # --- 判断结果 ---
    win_rate = new_model_wins / num_games
    print(f"评估完成！新模型胜率: {win_rate:.2%}")
    
    if win_rate > win_threshold:
        print(f"胜率超过阈值 {win_threshold:.0%}，接受新模型！")
        return True
    else:
        print(f"胜率未达到阈值 {win_threshold:.0%}，保留旧模型。")
        return False

if __name__ == '__main__':
    
    MODELS_DIR = "models"
    BEST_MODEL = os.path.join(MODELS_DIR, "best_model.pth")
    NEW_MODEL = os.path.join(MODELS_DIR, "new_model.pth")
    
    # 确保models文件夹存在
    os.makedirs(MODELS_DIR, exist_ok=True)

    # 假设new_model.pth已经由train.py生成
    if not os.path.exists(NEW_MODEL):
        print(f"错误：找不到新模型 {NEW_MODEL}。请先运行 train.py。")
        exit()
        
    # 假设best_model.pth是上一轮的最佳模型（第一次运行时可以是一个随机模型）
    if not os.path.exists(BEST_MODEL):
        print(f"找不到 {BEST_MODEL}，将创建一个随机权重的模型作为初始最佳模型。")
        torch.save(OthelloZeroNet().state_dict(), BEST_MODEL)

    accepted = evaluate_models(
        old_model_path=BEST_MODEL,
        new_model_path=NEW_MODEL,
        num_games=20, # 评估20局
        search_steps=100,
        win_threshold=0.55 # 胜率超过55%才接受
    )
    
    if accepted:
        # 如果新模型更好，就用它覆盖旧的最佳模型
        os.replace(NEW_MODEL, BEST_MODEL)
        print(f"已将 {NEW_MODEL} 重命名为 {BEST_MODEL}。")