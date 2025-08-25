import numpy as np
from enum import Enum

class Player(Enum):
    Black = 0
    White = 1
    def getop(self):
        return Player(self.value ^ 1)

class Dir(Enum):
    N = 1
    E = 2
    S = 3
    W = 4
    NE = 5
    SE = 6
    SW = 7
    NW = 8

class Pos(Enum):
    A1 = 63; B1 = 62; C1 = 61; D1 = 60; E1 = 59; F1 = 58; G1 = 57; H1 = 56;
    A2 = 55; B2 = 54; C2 = 53; D2 = 52; E2 = 51; F2 = 50; G2 = 49; H2 = 48;
    A3 = 47; B3 = 46; C3 = 45; D3 = 44; E3 = 43; F3 = 42; G3 = 41; H3 = 40;
    A4 = 39; B4 = 38; C4 = 37; D4 = 36; E4 = 35; F4 = 34; G4 = 33; H4 = 32;
    A5 = 31; B5 = 30; C5 = 29; D5 = 28; E5 = 27; F5 = 26; G5 = 25; H5 = 24;
    A6 = 23; B6 = 22; C6 = 21; D6 = 20; E6 = 19; F6 = 18; G6 = 17; H6 = 16;
    A7 = 15; B7 = 14; C7 = 13; D7 = 12; E7 = 11; F7 = 10; G7 = 9; H7 = 8;
    A8 = 7; B8 = 6; C8 = 5; D8 = 4; E8 = 3; F8 = 2; G8 = 1; H8 = 0;

    def index(self):
        return np.uint8(self.value)

    @staticmethod
    def index_to_pos(index):
        return Pos(index)

def trailing_zeros(n: np.uint64):
    x = int(n)
    if x == 0:
        return 64
    return (x & -x).bit_length() - 1

class Board():
    """
    棋盘类
    """
    def __init__(self, size = 8):
        self.size = size
        self.blackboard = np.uint64(0b0000000000000000000000000000100000010000000000000000000000000000)
        self.whiteboard = np.uint64(0b0000000000000000000000000001000000001000000000000000000000000000)

    def count(self, player: Player):
        if player == Player.Black:
            return bin(int(self.blackboard)).count('1')
        else:
            return bin(int(self.whiteboard)).count('1')

    @staticmethod
    def shift(b: np.uint64, dir: Dir) -> np.uint64:
        if dir == Dir.N:
            return np.uint64(b << np.uint64(8))
        elif dir == Dir.E:
            return (b >> np.uint64(1)) & np.uint64(0x7f7f7f7f7f7f7f7f)
        elif dir == Dir.S:
            return b >> np.uint64(8)
        elif dir == Dir.W:
            return (b << np.uint64(1)) & np.uint64(0xfefefefefefefefe)
        elif dir == Dir.NE:
            return (b << np.uint64(7)) & np.uint64(0x7f7f7f7f7f7f7f00)
        elif dir == Dir.SE:
            return (b >> np.uint64(9)) & np.uint64(0x007f7f7f7f7f7f7f)
        elif dir == Dir.SW:
            return (b >> np.uint64(7)) & np.uint64(0x00fefefefefefefe)
        elif dir == Dir.NW:
            return (b << np.uint64(9)) & np.uint64(0xfefefefefefefe00)

    def legal_move(self, player: Player) -> np.uint64:
        """
        返回合法步骤的棋盘
        """
        mask = ~(self.blackboard | self.whiteboard)
        iter_board = np.uint64(0)

        if player == Player.Black:
            current_player_board, current_opponent_board = self.blackboard, self.whiteboard
        else:
            current_player_board, current_opponent_board = self.whiteboard, self.blackboard

        for d in Dir:
            x = self.shift(current_player_board, d) & current_opponent_board
            x |= self.shift(x, d) & current_opponent_board
            x |= self.shift(x, d) & current_opponent_board
            x |= self.shift(x, d) & current_opponent_board
            x |= self.shift(x, d) & current_opponent_board
            x |= self.shift(x, d) & current_opponent_board
            iter_board |= self.shift(x, d) & mask

        return iter_board

    def legel_move_iter(self, player: Player):
        """
        合法步骤迭代器
        """
        from mcts_nn import Action  # Delayed import to avoid circular import
        mask = self.legal_move(player)
        if mask == 0:
            return  # 返回空生成器，for循环不会进入
        while mask != 0:
            last_zero_index = trailing_zeros(mask)
            mask &= np.uint64(mask - 1)
            pos = Pos.index_to_pos(last_zero_index)
            yield Action(board=self.place(player, pos), pos = pos)

    def is_final(self) -> bool:
        """
        终局判定
        """
        return self.legal_move(Player.Black) == 0 and self.legal_move(Player.White) == 0

    def get_board(self, player):
        """
        获得当前局面
        """
        if player == Player.Black:
            return self.blackboard
        else:
            return self.whiteboard

    def place(self, player: Player, pos: Pos):
        """
        返回新下完的棋盘实例
        """
        iter_board = np.uint64(0)
        mask = np.uint64(1)

        current_player_board = self.get_board(player) | (mask << np.uint64(pos.value))
        current_opponent_board = self.get_board(player.getop())
        for d in Dir:
            flips = np.uint64(0)
            x = self.shift(mask << np.uint64(pos.value), d) & current_opponent_board
            while x != 0:
                next_x = self.shift(x, d)
                if next_x & current_player_board:
                    flips |= x
                    break
                if next_x & current_opponent_board:
                    flips |= x
                    x = next_x & current_opponent_board
                else:
                    break
            iter_board |= flips

        new_Board = Board()
        if player == Player.Black:
            new_Board.blackboard = current_player_board ^ iter_board
            new_Board.whiteboard = current_opponent_board ^ iter_board
        else:
            new_Board.blackboard = current_opponent_board ^ iter_board
            new_Board.whiteboard = current_player_board ^ iter_board
        return new_Board

    @staticmethod
    def print_board(board: "Board"):
        print(" ABCDEFGH")
        for i in range(8):
            print(i + 1, end="")
            for j in range(8):
                mask = np.uint64(1) << np.uint64(63 - i * 8 - j)
                black_chess = board.blackboard & mask
                white_chess = board.whiteboard & mask
                if black_chess and white_chess:
                    print("?", end="")
                elif black_chess:
                    print("○", end="")
                elif white_chess:
                    print("●", end="")
                else:
                    print(" ", end="")
            print("")
        print("\n")