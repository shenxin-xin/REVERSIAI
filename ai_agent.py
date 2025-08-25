import torch
from collections import deque

import board
from model import OthelloZeroNet
from mcts_nn import MctsTree, state_to_tensor

class AIAgent:

    def __init__(self, model: OthelloZeroNet, search_steps: int = 400):
        
        self.model = model
        self.search_steps = search_steps
        # 在代理内部创建并持有MCTS引擎的实例
        self.mcts_tree = MctsTree(model=self.model)

    def get_move(self, current_board: board.Board, history: deque, 
                   current_player: board.Player, return_policy=False):
       
      
        best_action, root_node = self.mcts_tree.search(
            initial_board=current_board,
            initial_player=current_player,
            history=history,
            search_steps=self.search_steps
        )

        # 2. 检查是否需要返回pi张量 (用于生成训练数据)
        if return_policy:
            pi_tensor = torch.zeros(64)
            if root_node.n > 0:
                for child in root_node.children:
                    # 确保动作不是pass (-1)
                    if child.causing_action.pos != -1:
                        idx = child.causing_action.pos.value
                        pi_tensor[idx] = child.n / root_node.n
            
            return best_action, pi_tensor
        
        # 3. 默认只返回最佳动作 (用于GUI对战)
        return best_action
    
if __name__ == '__main__':
    print("--- 正在对 ai_agent.py 模块进行独立测试 ---")

    
    print("1. 正在创建随机权重的神经网络...")
    test_model = OthelloZeroNet()

    
    print("2. 正在初始化AIAgent...")
    # 测试时使用非常少的搜索次数，以加快速度
    ai_agent = AIAgent(model=test_model, search_steps=200) 
    print(f"   AI代理创建成功，每次决策将搜索 {ai_agent.search_steps} 次。")

    
    print("3. 正在准备初始游戏状态...")
    current_board = board.Board()
    history = deque(maxlen=3)
    current_player = board.Player.Black
    print("   初始棋盘:")
    board.Board.print_board(current_board)

    
    print("\n4. 正在调用 ai_agent.get_move() 方法...")
    try:
        best_action, pi_tensor = ai_agent.get_move(
            current_board=current_board,
            history=history,
            current_player=current_player,
            return_policy=True
        )
        print("   调用成功！")
        print(f"   AI建议的最佳走法是: {best_action.pos}")
        print(f"   返回的pi张量形状: {pi_tensor.shape}")
        print(f"   pi张量的值总和: {torch.sum(pi_tensor).item():.4f}")

    except Exception as e:
        print(f"!!! 调用失败，出现错误: {e}")
        import traceback
        traceback.print_exc()

    print("\n--- ai_agent.py 模块测试完毕 ---")