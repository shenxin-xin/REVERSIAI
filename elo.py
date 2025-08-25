import torch
from collections import deque
from tqdm import tqdm
import os
import glob
import itertools

import board
from model import OthelloZeroNet
from ai_agent import AIAgent


def expected_score(rating_a, rating_b):
    """A对B的期望得分"""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))

def update_elo(rating_a, rating_b, score_a, k=32):
 
    expected_a = expected_score(rating_a, rating_b)
    expected_b = 1 - expected_a
    score_b = 1 - score_a
    
    new_rating_a = rating_a + k * (score_a - expected_a)
    new_rating_b = rating_b + k * (score_b - expected_b)
    
    return new_rating_a, new_rating_b



class EloEvaluator:
    def __init__(self, models_dir="models", search_steps=100):
        self.models_dir = models_dir
        self.search_steps = search_steps
        self.model_paths = sorted(
            glob.glob(os.path.join(self.models_dir, "model_*.pth")),
            key=lambda x: int(os.path.basename(x).split('_')[1].split('.')[0])
        )
        
        # 初始化所有模型的ELO评分为1000
        self.elo_ratings = {os.path.basename(p): 1000 for p in self.model_paths}
        self.agents = self._load_agents()

    def _load_agents(self):
        
        agents = {}
        print("正在加载所有模型...")
        for path in tqdm(self.model_paths, desc="加载模型"):
            model_name = os.path.basename(path)
            net = OthelloZeroNet()
            net.load_state_dict(torch.load(path))
            agents[model_name] = AIAgent(model=net, search_steps=self.search_steps)
        return agents

    def play(self, player1_name, player2_name):
        """让两个模型对战一局"""
        # 随机决定谁执黑谁执白
        players_map = {board.Player.Black: player1_name, board.Player.White: player2_name}
        if torch.rand(1).item() > 0.5:
            players_map = {board.Player.Black: player2_name, board.Player.White: player1_name}

        current_board = board.Board()
        current_player = board.Player.Black
        history = deque(maxlen=3)

        while not current_board.is_final():
            ai_to_move = self.agents[players_map[current_player]]
            
            action = ai_to_move.get_move(current_board, history, current_player, return_policy=False)
            
            history.append(current_board)
            current_board = action.board
            current_player = current_player.getop()

        # 计算结果
        black_score = current_board.count(board.Player.Black)
        white_score = current_board.count(board.Player.White)

        if black_score == white_score:
            return 0.5, 0.5 
        
        winner = board.Player.Black if black_score > white_score else board.Player.White
        winner_name = players_map[winner]

        if winner_name == player1_name:
            return 1.0, 0.0 
        else:
            return 0.0, 1.0 

    def run_elo(self, games_per_matchup=10):
        
        model_names = list(self.agents.keys())
        # 创建所有不重复的对战组合
        matchups = list(itertools.combinations(model_names, 2))
        
        print(f"\n开始ELO比赛！共 {len(model_names)} 个模型，{len(matchups)} 组对决。")
        
        progress_bar = tqdm(matchups, desc="ELO锦标赛进度")
        for p1_name, p2_name in progress_bar:
            p1_wins = 0
            p2_wins = 0
            draws = 0
            
            for _ in range(games_per_matchup):
                score1, score2 = self.play(p1_name, p2_name)
                
                # 更新ELO分数
                elo1 = self.elo_ratings[p1_name]
                elo2 = self.elo_ratings[p2_name]
                new_elo1, new_elo2 = update_elo(elo1, elo2, score1)
                self.elo_ratings[p1_name] = new_elo1
                self.elo_ratings[p2_name] = new_elo2

                if score1 == 1: p1_wins += 1
                elif score2 == 1: p2_wins += 1
                else: draws += 1
            
            progress_bar.set_postfix_str(f"{p1_name} vs {p2_name} -> {p1_wins}:{p2_wins} ({draws} draws)")
        
        self.print_results()

    def print_results(self):
        """打印最终的排行榜"""
        print("\n" + "="*30)
        print(" ELO 最终排行榜")
        print("="*30)
        
        # 按ELO分数从高到低排序
        sorted_ratings = sorted(self.elo_ratings.items(), key=lambda item: item[1], reverse=True)
        
        print(f"{'排名':<5}{'模型':<15}{'ELO分数':<10}")
        print("-"*30)
        for rank, (name, rating) in enumerate(sorted_ratings):
            print(f"{rank+1:<5}{name:<15}{rating:<10.2f}")
        print("="*30)
        
        best_model_name = sorted_ratings[0][0]
        print(f"\n🏆 最强模型是: {best_model_name} 🏆")


if __name__ == '__main__':
    evaluator = EloEvaluator(models_dir="models", search_steps=100)
    evaluator.run_elo(games_per_matchup=10)