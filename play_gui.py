import tkinter as Tk
import tkinter.messagebox
from collections import deque
import time
import numpy as np
import torch

import board
from model import OthelloZeroNet
from ai_agent import AIAgent



neural_network = OthelloZeroNet()
neural_network.load_state_dict(torch.load('weight_now.pth', map_location=torch.device('cpu')))
neural_network.eval()

ai_player = AIAgent(model=neural_network, search_steps=400) # 可以调整搜索次数

class ReversiBoard(Tk.Canvas):
    cell_size = 50
    margin = 5
    
    def __init__(self, master):
        cwidth = 8 * self.cell_size + 2 * self.margin
        Tk.Canvas.__init__(self, master, relief=Tk.RAISED, bd=4, bg='white', width=cwidth, height=cwidth, cursor="hand2")
        
        self.board = board.Board()
        self.history = deque(maxlen=3)
        self.current_player = board.Player.Black
        self.PLAYER_SIDE = board.Player.Black
        self.AI_SIDE = board.Player.White
        
        self.is_game_over = False
        
        self.bind("<1>", self.handle_click)
        self.draw_grid()
        self.refresh_pieces()

    def draw_grid(self):
        """绘制棋盘网格"""
        for i in range(8):
            for j in range(8):
                bcolor = "#008000" # 深绿色
                x0 = i * self.cell_size + self.margin
                y0 = j * self.cell_size + self.margin
                self.create_rectangle(x0, y0, x0 + self.cell_size, y0 + self.cell_size, fill=bcolor, width=1)

    def refresh_pieces(self):
        self.delete("piece") # 删除所有旧棋子
        for i in range(8): # row
            for j in range(8): # col
                idx = 63 - (i * 8 + j)
                
                color = None
                if (int(self.board.blackboard) >> idx) & 1:
                    color = "black"
                elif (int(self.board.whiteboard) >> idx) & 1:
                    color = "white"
                
                if color:
                    x0 = j * self.cell_size + self.margin
                    y0 = i * self.cell_size + self.margin
                    self.create_oval(x0 + 4, y0 + 4, x0 + self.cell_size - 4, y0 + self.cell_size - 4, 
                                     fill=color, outline="gray", width=1, tags="piece")
        self.update()

    def handle_click(self, event):
        """处理玩家点击事件"""
        if self.is_game_over or self.current_player != self.PLAYER_SIDE:
            return

        col = int((self.canvasx(event.x) - self.margin) / self.cell_size)
        row = int((self.canvasy(event.y) - self.margin) / self.cell_size)

        if not (0 <= col < 8 and 0 <= row < 8):
            return

        move_pos_value = 63 - (row * 8 + col)
        move_pos = board.Pos(move_pos_value)

        # 检查是否为合法走法
        legal_moves_mask = self.board.legal_move(self.PLAYER_SIDE)
   
        player_move_mask = np.uint64(1 << move_pos_value)
        if not (player_move_mask & legal_moves_mask):
            return

        # 执行玩家的走法
        self.history.append(self.board)
        self.board = self.board.place(self.PLAYER_SIDE, move_pos)
        self.current_player = self.current_player.getop()
        self.refresh_pieces()

        # 延迟后触发AI下棋
        self.after(200, self.ai_move)

    def ai_move(self):
        """调用AIAgent"""
        while not self.board.is_final() and self.current_player == self.AI_SIDE:
            print("AI is thinking...")
            # 调用AI获取最佳动作
            ai_action = ai_player.get_move(self.board, self.history, self.AI_SIDE, return_policy=False)

            if ai_action.pos == -1: # AI pass
                print("AI passes.")
            else:
                print(f"AI chose: {ai_action.pos.name}")

            # 执行AI的走法
            self.history.append(self.board)
            self.board = ai_action.board
            self.current_player = self.current_player.getop()
            self.refresh_pieces()

            # 检查玩家是否需要pass
            if not self.board.is_final() and not self.board.legal_move(self.PLAYER_SIDE):
                print("You have no valid moves. AI continues.")
                self.current_player = self.current_player.getop() # 玩家pass，轮到AI
                self.update()
                time.sleep(0.5)
            else:
                break # 轮到玩家，跳出循环
        
        if self.board.is_final():
            self.show_result()

    def show_result(self):
        """显示游戏结果"""
        self.is_game_over = True
        black_score = self.board.count(board.Player.Black)
        white_score = self.board.count(board.Player.White)
        
        if black_score > white_score:
            result_msg = f"You win!\nscores: black {black_score} : {white_score} white"
        elif white_score > black_score:
            result_msg = f"You lose\nscores: black {black_score} : {white_score} white"
        else:
            result_msg = f"Draw\nscores: black {black_score} : {white_score} white"
        
        tkinter.messagebox.showinfo('GAME OVER', result_msg)

class ReversiApp(Tk.Frame):
    def __init__(self, master=None):
        Tk.Frame.__init__(self, master)
        self.master.title("REVERSI AI")
        
        self.board_canvas = ReversiBoard(self)
        self.board_canvas.pack(padx=10, pady=10)
        
        # 添加一个新游戏按钮
        new_game_button = Tk.Button(self, text="NEW GAME", command=self.new_game)
        new_game_button.pack(pady=5)

    def new_game(self):
        """重置棋盘开始新游戏"""
        self.board_canvas.destroy()
        self.board_canvas = ReversiBoard(self)
        self.board_canvas.pack(padx=10, pady=10)

if __name__ == '__main__':
    root = Tk.Tk()
    app = ReversiApp(root)
    app.pack()
    root.mainloop()