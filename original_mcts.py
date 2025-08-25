import numpy as np
import board
import copy
import random

class Gamestate:
    """
    对局信息
    包括：棋盘，搜索步数，玩家，历史信息，输出buffer
    """
    def __init__(self, board = board.Board(), search_steps = np.uint32(0),
                 player = board.Player.Black) -> None:
        self.board= board
        self.search_steps = search_steps
        self.player = player
        self.history = [board, board, board]
        self.buffer = []

class Action:
    """
    动作
    包括：合法动作，执行该动作后的棋盘
    """
    def __init__(self, board: board.Board, pos: board.Pos | int) -> None:
        self.board = board
        self.pos = pos

class MctsNode:
    """
    mcts节点
    包括：父节点，子节点列表，当前对局信息，造成这个节点的动作
    mcts相关数据：访问次数，评分，合法动作，未拓展的动作
    创建时会把所有合法动作加入未拓展动作列表中
    """
    def __init__(self, parent, state: Gamestate, causing_action: Action) -> None:
        """
        causing_action仅当创建root时为None
        """
        untried_actions = list(state.board.legel_move_iter(state.player))
        self.parent = parent
        self.children: list["MctsNode"] = []
        self.state = state
        self.causing_action = causing_action
        self.n = 0
        self.q = 0
        self.legal_actions: list[Action] = []
        self.untried_actions: list[Action] = untried_actions

    def terminated(self):
        """
        该节点是否是终局
        返回一个布尔值
        """
        return self.state.board.is_final()

    def has_been_expanded_on(self, action: Action):
        """
        检查该节点是否对action进行过拓展
        如果是返回拓展后的节点
        否则返回None
        """
        for child in self.children:
            if child.causing_action.pos == action.pos:
                return child
        return None

    @staticmethod
    def simulation_policy(state: Gamestate):
        legal_actiton = state.board.legal_move(state.player)
        for pos in [board.Pos.A1, board.Pos.A8, board.Pos.H1, board.Pos.H8]:
            if legal_actiton & (np.uint64(1) << np.uint64(pos.value)) != 0:
                action = Action(board = state.board.place(state.player, pos), pos = pos)
                return action
        possible_legal_move = (i for i in state.board.legel_move_iter(state.player))
        lst = list(possible_legal_move)
        return None if not lst else random.choice(lst)

    def simulation(self) -> int:
        """
        模拟
        返回一个点数
        """
        current_state = copy.copy(self.state)
        passed = False
        while True:
            target_action = self.simulation_policy(current_state)
            if target_action == None:
                if passed:
                    break
                passed = True
                current_state = Gamestate(board=current_state.board, search_steps=current_state.search_steps + 1,
                                          player=current_state.player.getop())
            else:
                passed = False
                current_state = Gamestate(board=target_action.board, search_steps=current_state.search_steps + 1,
                                          player=current_state.player.getop())
        target_board = current_state.board
        point = target_board.count(self.state.player) - target_board.count(self.state.player.getop())
        if point > 0:
            return 1
        elif point < 0:
            return -1
        else:
            return 0

class MctsTree:
    """
    MCTS搜索树
    """
    def __init__(self, board: board.Board, player: board.Player) -> None:
        """
        初始化起始根节点
        """
        self.root = MctsNode(parent=None, state=Gamestate(board=board, search_steps=np.uint32(0), player=player),
                             causing_action=Action(board=board, pos=-1))

    def selection(self, node: MctsNode, c: np.float32):
        """
        选择
        返回一个有未拓展动作的节点或终局节点
        使用uct公式时，对于己方走子需要选择分数最高的，对于对方走子需要选择分数最低的
        """
        current_node = node
        while True:
            if current_node == None or current_node.terminated():
                return current_node

            untried_action_list = current_node.untried_actions
            if len(untried_action_list) == 0:
                acc = [-99999, None]
                children_iter = current_node.children
                for child in children_iter:
                    point = -child.q / np.float32(child.n) + c * np.sqrt(np.log(np.float32(current_node.n)) / (np.float32(child.n)))
                    if point > acc[0]:
                        acc = [point, child]
                current_node = acc[1]
            else:
                return current_node

    @staticmethod
    def expansion_on_action(node: MctsNode, action: Action):
        """
        用于拓展的辅助函数
        返回node执行action后的新节点
        """
        new_state = Gamestate(board=action.board, player=node.state.player.getop(), search_steps=node.state.search_steps + 1)
        new_child_node = MctsNode(state=new_state, parent=node, causing_action=action)
        node.children.append(new_child_node)
        return new_child_node

    def expansion(self, node: MctsNode):
        """
        输入一个含有未拓展动作的节点
        随机选择一个动作创建新节点，连接到该节点上
        返回新的子节点
        """
        if not node.untried_actions:
            raise Exception("Expansion on a node without untried action")
        action = random.choice(node.untried_actions)
        new_child_node = self.expansion_on_action(node=node, action=action)
        node.untried_actions.remove(action)
        return new_child_node

    def op_callback(self, node: MctsNode, action: Action):
        """
        用于回调对手走棋后的搜索树
        如果node已经扩展了action，返回执行该action后的节点
        如果node还未扩展action，则执行扩展，返回执行该action后的节点
        """
        new_node = node.has_been_expanded_on(action)
        if new_node:
            return new_node

        if action.pos == -1:
            # 空过
            # 为对手创建一个空过节点
            new_pass_node = self.expansion_on_action(node=node, action=action)
            return new_pass_node
        else:
            # 非空过
            for a in node.untried_actions:
                if a.pos == action.pos:
                    node.untried_actions.remove(a)
                    new_child_node = self.expansion_on_action(node=node, action=action)
                    return new_child_node
            raise Exception(f"action {action.pos} illegal")

    def backpropagate(self, node: MctsNode, reward: int):
        """
        反向传播
        """
        current_node = node
        while True:
            current_node.n += 1
            current_node.q += reward
            reward = -reward
            if current_node.parent == None:
                break
            else:
                current_node = current_node.parent

    def move(self, node: MctsNode, search_steps: int, c: np.float32) -> MctsNode | None:
        """
        用蒙特卡洛走子
        返回被选择次数最多的子节点
        """
        for _ in range(search_steps):
            selected_node = self.selection(node=node, c=c)
            if selected_node == None or selected_node.terminated():
                continue
            expansion_target = self.expansion(selected_node)
            if expansion_target:
                reward = expansion_target.simulation()
                self.backpropagate(expansion_target, reward)

        max_node = [-9999, None]
        if len(node.children) == 0:
            # 无棋可走
            new_state = Gamestate(board=node.state.board, player=node.state.player.getop(), search_steps=node.state.search_steps + 1)
            new_child_node = MctsNode(state=new_state, parent=node, causing_action=Action(board=node.state.board, pos=-1))
            node.children.append(new_child_node)
            return None
        for child in node.children:
            if child.n > max_node[0]:
                max_node = [child.n, child]
        return max_node[1]