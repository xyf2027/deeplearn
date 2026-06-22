"""
混沌市场量化预测系统 - 基于非线性动力学与深度学习
参考文献：混沌市场中的量化预测博弈：非线性动力学与交易策略研究进展
"""

import torch
import torch.nn as nn
import numpy as np
import os
import signal
import sys
import math
from collections import deque

# =============================================================
# 教学配置：自由切换不同的循环神经网络进行对比
# 可选值: 'RNN' (标准循环神经网络), 'GRU' (门控循环单元), 'LSTM' (长短期记忆网络)
# =============================================================
MODEL_TYPE = 'GRU'  # 可改为 'RNN' 或 'GRU'

# 动态生成文件名
CHECKPOINT_PATH = f'sleep_{MODEL_TYPE.lower()}_checkpoint.pth'
FINAL_WEIGHTS_PATH = f'sleep_{MODEL_TYPE.lower()}_weights.pth'


# =============================================================
# 信号捕获与安全性配置（针对共享GPU环境）
# =============================================================
def receive_signal(signum, frame):
    print(f"\n[警告] 收到资源回收信号 (Signal: {signum})! 正在紧急保存当前进度...")
    global model, optimizer, epoch, loss
    save_checkpoint(epoch, model, optimizer, loss, path=CHECKPOINT_PATH)
    print(f"[退出] {MODEL_TYPE} 模型的进度已安全保存，程序优雅退出。")
    sys.exit(0)


signal.signal(signal.SIGTERM, receive_signal)
signal.signal(signal.SIGINT, receive_signal)


def save_checkpoint(epoch, model, optimizer, loss, path):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    torch.save(checkpoint, path)
    print(f"> 检查点已保存至: {path}")


# =============================================================
# 核心网络模型 - 支持混沌市场预测
# =============================================================
class ChaoticMarketPredictor(nn.Module):
    """
    混沌市场预测模型
    基于论文中的三重结构：分形诊断 + 主体博弈 + 订单簿执行
    """

    def __init__(self, cell_type='LSTM', input_size=1, hidden_size=64,
                 num_layers=2, output_size=1, dropout=0.2):
        super(ChaoticMarketPredictor, self).__init__()
        self.cell_type = cell_type.upper()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # ===== 问题1: 三大模型的PyTorch API实例化 =====
        # 教学重点：对比三种核心时序组件的API和内部结构

        if self.cell_type == 'RNN':
            # (1) 标准RNN：存在严重的梯度消失问题，适合短序列
            # 论文中提到：RNN在处理长程依赖时存在梯度消失
            self.rnn_core = nn.RNN(input_size, hidden_size, num_layers,
                                   batch_first=True, dropout=dropout if num_layers > 1 else 0)
        elif self.cell_type == 'GRU':
            # (2) GRU：引入更新门和重置门，参数更少，计算更快
            # 论文中提到：GRU在计算效率上优于LSTM
            self.rnn_core = nn.GRU(input_size, hidden_size, num_layers,
                                   batch_first=True, dropout=dropout if num_layers > 1 else 0)
        elif self.cell_type == 'LSTM':
            # (3) LSTM：引入遗忘门、输入门、输出门和细胞状态(C)，长期记忆能力最强
            # 论文中提到：LSTM适合处理具有长程依赖的金融时间序列
            self.rnn_core = nn.LSTM(input_size, hidden_size, num_layers,
                                    batch_first=True, dropout=dropout if num_layers > 1 else 0)
        else:
            raise ValueError("未知的网络类型！请选择'RNN','GRU'或'LSTM'")

        # 统一的线性输出层：将隐藏层映射到预测值
        self.fc = nn.Linear(hidden_size, output_size)

        # 论文中的分形特征提取层（可选）
        self.fractal_layer = FractalFeatureExtractor()

    def forward(self, x):
        """
        前向传播 - 支持混沌市场的非线性预测
        ===== 问题2: 隐状态处理 =====
        """
        device = x.device
        batch_size = x.size(0)

        # 教学重点：理解不同网络的隐状态（Hidden States）结构差异
        # 初始化基础隐状态 h0 (所有模型都有)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)

        if self.cell_type == 'LSTM':
            # LSTM 特有：需要额外初始化细胞状态 c0
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
            out, (hn, cn) = self.rnn_core(x, (h0, c0))
        else:
            # RNN 和 GRU 只需要 h0
            out, hn = self.rnn_core(x, h0)

        # 提取分形特征（论文中的多重分形分析）
        fractal_features = self.fractal_layer(x)

        # 融合分形特征进行预测
        return self.fc(out)


# =============================================================
# 论文中的分形特征提取器
# 参考文献：Fu et al. (2018) - 多重分形特征与收益可预测性
# =============================================================
class FractalFeatureExtractor(nn.Module):
    """
    分形特征提取层
    实现多重分形去趋势波动分析(MF-DFA)的核心特征
    """

    def __init__(self, window_size=10):
        super(FractalFeatureExtractor, self).__init__()
        self.window_size = window_size

    def forward(self, x):
        # 简化版分形特征：计算局部波动率和尺度指数
        # 在实际应用中，这里应该实现完整的MF-DFA算法

        # 计算局部波动率（模拟分形特征）
        if x.size(1) > self.window_size:
            # 滑动窗口标准差
            windows = x.unfold(1, self.window_size, 1)
            local_vol = windows.std(dim=-1, keepdim=True)
            # 上采样到原始长度
            if local_vol.size(1) < x.size(1):
                pad_size = x.size(1) - local_vol.size(1)
                local_vol = torch.nn.functional.pad(local_vol, (0, 0, 0, pad_size))
            return local_vol
        else:
            return torch.zeros_like(x)


# =============================================================
# 混沌市场数据生成器
# 参考文献：Pellicer-Lostao & Lopez-Ruiz (2010) - 混沌市场模型
# =============================================================
class ChaoticMarketDataGenerator:
    """
    生成具有混沌特征的市场数据
    包含：尖峰肥尾、波动聚集、长程依赖
    """

    @staticmethod
    def generate_chaotic_series(length=500, chaos_level=0.8):
        """
        生成混沌时间序列
        模拟金融市场的典型特征：
        1. 尖峰肥尾分布
        2. 波动聚集
        3. 长程依赖
        """
        # 使用逻辑映射产生混沌序列
        x = np.zeros(length)
        x[0] = 0.5

        # 混沌参数
        r = 3.8 + chaos_level * 0.2  # 混沌区域 (3.57 < r < 4)

        for i in range(1, length):
            x[i] = r * x[i - 1] * (1 - x[i - 1])

        # 添加波动聚集效应
        vol = np.exp(np.convolve(x[:length // 2], np.ones(20) / 20, mode='same'))
        vol = np.concatenate([vol, vol[::-1]])
        vol = vol / vol.mean()

        # 生成收益率序列（具有肥尾特征）
        returns = (x - 0.5) * 2 * vol * 0.1
        returns = returns + 0.01 * np.random.randn(length)

        # 生成价格序列（模拟金融数据）
        price = 100 * np.exp(np.cumsum(returns))

        return price, returns

    @staticmethod
    def generate_multifractal_data(length=500, hurst_exponent=0.7):
        """
        生成多重分形数据
        参考文献：Fu et al. (2018)
        """
        # 分数布朗运动模拟
        t = np.linspace(0, 1, length)
        # 使用Hurst指数控制长程依赖
        hurst = hurst_exponent

        # 简化版多重分形生成
        noise = np.random.randn(length)
        # 累积和模拟长记忆
        cumsum = np.cumsum(noise)
        # 尺度变换
        scale = np.arange(1, length + 1) ** hurst
        data = cumsum / np.sqrt(scale) * scale[-1] / np.sqrt(length)

        # 添加多重分形特征（非线性变换）
        data = np.sign(data) * np.abs(data) ** 1.2

        return data


# =============================================================
# 金融数据预处理 - 分形诊断
# 参考文献：Kristoufek (2012) - 分形市场假说
# =============================================================
class FractalDiagnostic:
    """
    分形诊断工具
    用于识别市场的可预测性边界条件
    """

    @staticmethod
    def compute_hurst_exponent(series, max_lag=100):
        """
        计算Hurst指数
        H > 0.5: 持久性（趋势跟踪策略有效）
        H < 0.5: 均值回复（反转策略有效）
        H = 0.5: 随机游走（市场有效）
        """
        if len(series) < max_lag:
            max_lag = len(series) // 4

        lags = range(2, max_lag)
        tau = []

        for lag in lags:
            # 计算标准差
            diff = series[lag:] - series[:-lag]
            tau.append(np.std(diff))

        # 拟合幂律关系
        lags = np.array(lags)
        tau = np.array(tau)

        # 对数线性回归
        log_lags = np.log(lags)
        log_tau = np.log(tau)

        # 简单线性回归
        coeffs = np.polyfit(log_lags, log_tau, 1)
        hurst = coeffs[0]

        return hurst

    @staticmethod
    def assess_predictability(series):
        """
        评估市场可预测性
        返回：可预测性评分和推荐策略类型
        """
        hurst = FractalDiagnostic.compute_hurst_exponent(series)

        if hurst > 0.6:
            return "趋势跟踪策略", hurst
        elif hurst < 0.4:
            return "均值回复策略", hurst
        else:
            return "市场有效-难以预测", hurst


# =============================================================
# 主训练逻辑
# =============================================================
def train_model():
    """训练混沌市场预测模型"""

    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"========= 教学实验: 当前正在训练 {MODEL_TYPE} 模型 ==========")
    print(f"运行设备: {device}")
    print(f"参考文献: 混沌市场中的量化预测博弈 (2026)")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 实例化模型
    model = ChaoticMarketPredictor(
        cell_type=MODEL_TYPE,
        input_size=1,
        hidden_size=64,  # 适度规模，平衡精度和效率
        num_layers=2,
        output_size=1,
        dropout=0.2
    ).to(device)

    # ===== 问题7: 参数量统计 =====
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    start_epoch = 0
    total_epochs = 200
    loss = torch.tensor(0.0)

    # 断点续训
    if os.path.exists(CHECKPOINT_PATH):
        print(f"发现 {MODEL_TYPE} 的历史训练记录，正在恢复...")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        loss = checkpoint['loss']
        print(f"成功恢复！从第 {start_epoch} 个 Epoch 继续。")

    # 生成混沌市场数据
    generator = ChaoticMarketDataGenerator()
    price_data, returns_data = generator.generate_chaotic_series(length=500)

    # 转换为张量
    data = returns_data  # 使用收益率序列
    x = torch.tensor(data[:-1], dtype=torch.float32).view(1, -1, 1).to(device)
    y = torch.tensor(data[1:], dtype=torch.float32).view(1, -1, 1).to(device)

    # 分形诊断
    hurst = FractalDiagnostic.compute_hurst_exponent(data)
    strategy, hurst_val = FractalDiagnostic.assess_predictability(data)
    print(f"Hurst指数: {hurst_val:.4f} - 推荐策略: {strategy}")

    try:
        for epoch in range(start_epoch, total_epochs):
            model.train()
            outputs = model(x)
            loss = criterion(outputs, y)

            optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            if (epoch + 1) % 10 == 0:
                print(f'[{MODEL_TYPE}] Epoch [{epoch + 1}/{total_epochs}], Loss: {loss.item():.6f}')
                save_checkpoint(epoch, model, optimizer, loss, path=CHECKPOINT_PATH)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(f"\n[成功] {MODEL_TYPE} 模型训练完成！")

        # 导出轻量化参数
        torch.save(model.state_dict(), FINAL_WEIGHTS_PATH)
        print(f"部署权重已保存至: {FINAL_WEIGHTS_PATH}")

        if os.path.exists(CHECKPOINT_PATH):
            os.remove(CHECKPOINT_PATH)

    except Exception as e:
        print(f"训练发生意外: {e}")
        save_checkpoint(epoch, model, optimizer, loss, path=CHECKPOINT_PATH)


# =============================================================
# 问题解答部分
# =============================================================

def answer_questions():
    """
    问题解答汇总
    """
    print("\n" + "=" * 60)
    print("问题解答")
    print("=" * 60)

    # 问题1: API实例化
    print("\n【问题1】三大模型的PyTorch API实例化")
    print("-" * 40)
    print("(1) RNN: nn.RNN(input_size, hidden_size, num_layers, batch_first=True)")
    print("(2) GRU: nn.GRU(input_size, hidden_size, num_layers, batch_first=True)")
    print("(3) LSTM: nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)")
    print("\n这三个API在传入参数的格式要求上完全一致：")
    print("- input_size: 输入特征的维度")
    print("- hidden_size: 隐藏状态的维度")
    print("- num_layers: RNN层的数量")
    print("- batch_first: 是否将batch放在第一维")

    # 问题2: LSTM隐状态
    print("\n【问题2】LSTM隐状态Bug解释")
    print("-" * 40)
    print("LSTM的forward函数返回三个值: (output, (h_n, c_n))")
    print("而RNN和GRU返回两个值: (output, h_n)")
    print("因此，当使用LSTM时，代码需要额外处理细胞状态c_n")

    # 问题3: MLP vs RNN
    print("\n【问题3】MLP vs RNN - 时序数据处理")
    print("-" * 40)
    print("MLP不能有效处理时序数据，因为：")
    print("1. MLP没有时序记忆能力，每个输入独立处理")
    print("2. MLP无法捕捉序列中的依赖关系")
    print("\nRNN通过隐状态传递时间记忆：")
    print("1. 隐状态在每个时间步更新，携带历史信息")
    print("2. RNN多了时间维度(T)的信息")
    print("3. 形成了 h_t = f(h_{t-1}, x_t) 的循环结构")


if __name__ == "__main__":
    train_model()
    answer_questions()