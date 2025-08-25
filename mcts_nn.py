import torch
import numpy as np
from typing import Union
import board
import math
from collections import deque

from model import OthelloZeroNet

class Gamestate:
    def __init__(self, board: board.Board, player: board.Player) -> None:
        self.board = board
        self.player = player

class Action:
    def __init__(self, board: board.Board, pos: Union[board.Pos, int]) -> None:
        self.board = board
        self.pos = pos
# --- 1. 辅助函数：棋盘状态到张量的转换 ---
def state_to_tensor(current_board: board.Board, history: deque, current_player: board.Player):
    """
    - 通道0~2：前三步历史局面（黑） (从最远到最近)
    - 通道3~5：前三步历史局面（白） (从最远到最近)
    - 通道6：当前合法步
    - 通道7：当前走子方 (1.0 for 'b', 0.0 for 'w')
    - 通道8：当前局面（黑）
    - 通道9：当前局面（白）

    """
    board_size = 8
    tensor = np.zeros((10, board_size, board_size), dtype=np.float32)

    def bitboard_to_plane(bitboard):
        plane = np.zeros((board_size, board_size), dtype=np.float32)
        for i in range(64):
            if (int(bitboard) >> i) & 1:
                row, col = (63 - i) // 8, (63 - i) % 8
                plane[row, col] = 1.0
        return plane

    # 填充历史局面 (通道 0-5)
    for i, hist_board in enumerate(history):
        tensor[i] = bitboard_to_plane(hist_board.blackboard)
        tensor[i + 3] = bitboard_to_plane(hist_board.whiteboard)
    
    # 填充当前局面 (通道 6-9)
    tensor[8] = bitboard_to_plane(current_board.blackboard)
    tensor[9] = bitboard_to_plane(current_board.whiteboard)
    legal_moves_mask = current_board.legal_move(current_player)
    tensor[6] = bitboard_to_plane(legal_moves_mask)
    if current_player == board.Player.Black:
        tensor[7, :, :] = 1.0
    
    return torch.from_numpy(tensor)


class MctsNode:
    """
    【修改后】的MCTS节点
    - 移除了 simulation() 方法
    - q 现在代表平均价值 (来自NN)
    - 增加了 p (先验概率, 来自NN)
    """
    def __init__(self, parent, state: Gamestate, causing_action: Action, prior_p: float):
        self.parent = parent
        self.children: list["MctsNode"] = []
        self.state = state
        self.causing_action = causing_action
        
        self.n = 0          # 访问次数 (Visit count)
        self.q = 0.0        # 平均价值 (Mean action value)
        self.p = prior_p    # 先验概率 (Prior probability)

    def is_fully_expanded(self):
        return len(self.children) > 0

    def uct_value(self, c_param: float) -> float:
        """
        【修改后】使用PUCT公式计算节点的价值 (Q + U)
        """
        # U项：鼓励探索神经网络认为有价值且访问次数较少的节点
        u = c_param * self.p * (math.sqrt(self.parent.n) / (1 + self.n))
        # Q项：利用已知信息，选择平均胜率最高的节点
        return self.q + u

    def select_child(self, c_param: float):
        """根据PUCT值选择最佳子节点"""

        best_child = max(self.children, key=lambda child: child.uct_value(c_param))
        
        return best_child

    def backpropagate(self, value: float):
        """【修改后】反向传播神经网络返回的价值"""
        self.n += 1
        # Q值更新使用平均值法，更稳定
        self.q += (value - self.q) / self.n
        if self.parent:
            # 对于父节点（对手）来说，价值是相反的
            self.parent.backpropagate(-value)

class MctsTree:
    """
    【修改后】的MCTS搜索树
    - 引入了神经网络
    - 修改了选择、扩展、反向传播的逻辑
    - 完全移除了 simulation
    """
    def __init__(self, model: OthelloZeroNet, c_param: float = 1.41):
        self.root = None
        self.model = model
        self.model.eval() # 确保模型处于评估模式
        self.c_param = c_param

    def _expand_and_evaluate(self, node: MctsNode, history: deque):
        """
        【新增】的扩展 + 评估阶段
        """
        # 1. 将当前节点状态转换为神经网络输入
        input_tensor = state_to_tensor(node.state.board, history, node.state.player)
        batched_input = input_tensor.unsqueeze(0)
        
        with torch.no_grad():
            # 2. 调用神经网络进行一次前向传播
            policy_logits, value_tensor = self.model(batched_input)
        # 3. 获取价值(V)用于反向传播
        value = value_tensor.item()
        # 4. 获取策略(P)用于创建子节点
        policy_probs = torch.softmax(policy_logits,dim=1).squeeze(0)

        # 5. 为所有合法动作创建子节点
        possible_actions = list(node.state.board.legel_move_iter(node.state.player))
        
        if not possible_actions: # 如果pass
            
            pass_action = Action(board=node.state.board, pos=-1)
            new_state = Gamestate(board=node.state.board, player=node.state.player.getop())
            # Pass的先验概率可以设为很小的值或1.0
            new_child_node = MctsNode(parent=node, state=new_state, 
                                      causing_action=pass_action, prior_p=1e-4)
            node.children.append(new_child_node)
        else:
            for action in possible_actions:
                idx = action.pos.value
                prior_p = policy_probs[idx].item()
                new_state = Gamestate(board=action.board, player=node.state.player.getop())
                new_child_node = MctsNode(parent=node, state=new_state, 
                                          causing_action=action, prior_p=prior_p)
                node.children.append(new_child_node)
        return value

    def search(self, initial_board: board.Board, initial_player: board.Player,
               history: deque, search_steps: int):
        """
        【修改后】的主搜索循环
        """
        # 创建根节点
        initial_action = Action(board=initial_board, pos=-1)
        root_state = Gamestate(board=initial_board, player=initial_player)
        self.root = MctsNode(parent=None, state=root_state, causing_action=initial_action, prior_p=0.0)

        for step in range(search_steps):
            node = self.root
            
            # 1. 选择
            select_depth = 0
            while node.is_fully_expanded():
                
                if node.state.board.is_final():
                    print(f"[DEBUG] 到达终局，选择阶段提前终止，深度: {select_depth}")
                    break
                node = node.select_child(self.c_param)
                select_depth += 1
                if select_depth > 100:
                    
                    break
            # 如果不是终局，就进行扩展和反向传播
            if not node.state.board.is_final():
                # 2. 扩展 + 评估
                value = self._expand_and_evaluate(node, history)
                # 3. 反向传播
                node.backpropagate(value)
        # 搜索结束后，根据访问次数返回最被看好的节点
        if not self.root.children:
            print("[ERROR] MCTS搜索后根节点无子节点，返回None")
            return None, self.root
        most_visited_child = max(self.root.children, key=lambda child: child.n)
        return most_visited_child.causing_action, self.root
    
    

   