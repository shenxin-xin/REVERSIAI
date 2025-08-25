import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    """
    一个残差块，包含两个卷积层和跳跃连接。
    """
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity 
        out = F.relu(out)
        return out



class OthelloZeroNet(nn.Module):
    def __init__(self, num_residual_blocks=10, trunk_channels=64, board_size=8, num_input_channels=10):
        """
            num_residual_blocks (int): 主干网络中的残差块数量
            trunk_channels (int): 初始卷积层输出通道数
            board_size (int): 棋盘边长
            num_input_channels (int): 神经网络的输入通道数
        """
        super(OthelloZeroNet, self).__init__()
        self.trunk_channels = trunk_channels
        self.board_size = board_size
        
        # 初始卷积层
        self.initial_conv = nn.Sequential(
            nn.Conv2d(num_input_channels, trunk_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(trunk_channels),
            nn.ReLU()
        )
        
        # 主干网络：多个残差块
        self.trunk_blocks = nn.Sequential(
            *[ResidualBlock(trunk_channels) for _ in range(num_residual_blocks)]
        )
        
        # Policy Head：预测所有可能走子的概率分布
        # 卷积层
        self.policy_conv = nn.Sequential(
            nn.Conv2d(trunk_channels, 2, kernel_size=1),
            nn.BatchNorm2d(2),
            nn.ReLU()
        )
        # 全连接层：将特征图展平并输出为64个走子概率
        self.policy_fc = nn.Linear(2 * board_size * board_size, board_size * board_size)
        
        # Value Head：预测当前局面的胜率
        # 卷积层
        self.value_conv = nn.Sequential(
            nn.Conv2d(trunk_channels, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.ReLU()
        )
        # 全连接层
        self.value_fc1 = nn.Linear(1 * board_size * board_size, 64)
        # 输出单个胜率值
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        """
         x (torch.Tensor): 输入张量，形状为 (batch_size, num_input_channels, board_size, board_size)
        """
        
        x = self.initial_conv(x)
        x = self.trunk_blocks(x)
        
        policy = self.policy_conv(x)
        policy = policy.view(-1, 2 * self.board_size * self.board_size)
        policy = self.policy_fc(policy)
        policy_output = F.log_softmax(policy, dim=1) # 使用log_softmax以配合交叉熵损失
        
        value = self.value_conv(x)
        value = value.view(-1, 1 * self.board_size * self.board_size)
        value = F.relu(self.value_fc1(value))
        value_output = torch.tanh(self.value_fc2(value))
        
        return policy_output, value_output
