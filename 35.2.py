"""
本地推理服务器 - 混沌市场预测部署
端口: 8766 (避免端口冲突)
参考文献：混沌市场中的量化预测博弈：非线性动力学与交易策略研究进展
"""

import torch
import torch.nn as nn
import numpy as np
import asyncio
import json
import time
import random
import websockets
from collections import deque
import os

# =======================
# 工业现场配置
# =======================
MODEL_TYPE = 'GRU'  # 可修改为 'RNN' 或 'GRU'
WEIGHTS_PATH = f'sleep_{MODEL_TYPE.lower()}_weights.pth'
HOST = "127.0.0.1"
PORT = 8766


# =======================
# 模型定义（与云端保持一致）
# =======================
class ChaoticMarketPredictor(nn.Module):
    """混沌市场预测模型"""

    def __init__(self, cell_type='LSTM', input_size=1, hidden_size=64,
                 num_layers=2, output_size=1):
        super(ChaoticMarketPredictor, self).__init__()
        self.cell_type = cell_type.upper()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        if self.cell_type == 'RNN':
            self.rnn_core = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        elif self.cell_type == 'GRU':
            self.rnn_core = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        elif self.cell_type == 'LSTM':
            self.rnn_core = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        else:
            raise ValueError("未知的网络类型！")

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """
        x: [batch_size, seq_len, input_size]
        """
        device = x.device
        batch_size = x.size(0)

        # 初始化隐状态: [num_layers, batch_size, hidden_size]
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)

        if self.cell_type == 'LSTM':
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
            out, (hn, cn) = self.rnn_core(x, (h0, c0))
        else:
            out, hn = self.rnn_core(x, h0)

        # 取最后一个时间步的输出
        return self.fc(out[:, -1, :])


# =======================
# 分形诊断工具（修复版）
# =======================
class FractalDiagnostic:
    """分形诊断 - 实时评估市场状态"""

    @staticmethod
    def compute_hurst(series, max_lag=50):
        """计算Hurst指数 - 使用NumPy数组"""
        # 转换为NumPy数组
        series = np.array(series)

        if len(series) < max_lag:
            return 0.5

        lags = range(2, min(max_lag, len(series) // 2))
        tau = []

        for lag in lags:
            # 现在 series 是 NumPy 数组，可以正常运算
            diff = series[lag:] - series[:-lag]
            tau.append(np.std(diff))

        if len(tau) > 1:
            log_lags = np.log(np.array(lags))
            log_tau = np.log(np.array(tau))
            coeffs = np.polyfit(log_lags, log_tau, 1)
            return coeffs[0]
        return 0.5

    @staticmethod
    def get_market_state(hurst):
        """根据Hurst指数判断市场状态"""
        if hurst > 0.6:
            return "趋势跟踪"
        elif hurst < 0.4:
            return "均值回复"
        else:
            return "随机游走"


# =======================
# 主数据流处理
# =======================
async def stream_data(websocket):
    """WebSocket数据流 - 实时遥测"""
    print(f"\n[终端接入] 客户端已连接。开始下发 {MODEL_TYPE} 遥测数据...")

    # 初始化模型
    model = ChaoticMarketPredictor(cell_type=MODEL_TYPE)

    # 加载权重
    if os.path.exists(WEIGHTS_PATH):
        try:
            model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=torch.device('cpu')))
            model.eval()
            print(f"[系统] 成功加载本地权重文件: {WEIGHTS_PATH}")
        except Exception as e:
            print(f"[警告] 加载权重失败: {e}")
    else:
        print(f"[警告] 未找到 {WEIGHTS_PATH}，使用随机权重演示")

    # 生成测试数据
    t = np.linspace(0, 100, 3000)
    test_signal = np.sin(t) + 0.5 * np.cos(t * 2.5) + np.random.normal(0, 0.05, t.shape)

    signal_buffer = deque(maxlen=100)
    history = deque(maxlen=10)  # 用过去10个点预测下一个点

    try:
        with torch.no_grad():
            for i in range(len(test_signal) - 1):
                start_time = time.time()

                # 收集历史数据构建序列
                history.append(test_signal[i])

                if len(history) >= 10:
                    seq_input = torch.tensor(list(history), dtype=torch.float32).view(1, -1, 1)
                    pred_point = model(seq_input).item()
                else:
                    pred_point = test_signal[i]

                actual_point = test_signal[i + 1]

                signal_buffer.append(actual_point)

                # 计算Hurst指数
                if len(signal_buffer) >= 50:
                    try:
                        hurst = FractalDiagnostic.compute_hurst(list(signal_buffer))
                        market_state = FractalDiagnostic.get_market_state(hurst)
                    except Exception as e:
                        hurst = 0.5
                        market_state = "计算中"
                else:
                    hurst = 0.5
                    market_state = "诊断中"

                error_abs = abs(float(actual_point) - float(pred_point))
                calc_time = (time.time() - start_time) * 1000
                simulated_latency = calc_time + random.uniform(5.0, 15.0)

                payload = {
                    "timestamp": time.time() * 1000,
                    "model_type": MODEL_TYPE,
                    "ch1_actual": float(actual_point),
                    "ch2_predict": float(pred_point),
                    "error_abs": round(error_abs, 6),
                    "latency_ms": round(simulated_latency, 2),
                    "hurst_index": round(hurst, 4),
                    "market_state": market_state
                }

                await websocket.send(json.dumps(payload))
                await asyncio.sleep(0.03)

    except websockets.exceptions.ConnectionClosed:
        print(f"[断开] 客户端已断开连接")
    except Exception as e:
        print(f"[异常] 发生错误: {e}")
        import traceback
        traceback.print_exc()


# =======================
# 主函数
# =======================
async def main():
    async with websockets.serve(stream_data, HOST, PORT):
        print("=" * 60)
        print(" [SYS] 工业级边缘计算遥测终端已启动")
        print(f" [SYS] 当前挂载计算核心: {MODEL_TYPE}")
        print(f" [SYS] 监听地址: ws://{HOST}:{PORT}")
        print(" [SYS] 分形诊断: 已启用")
        print("=" * 60)
        print("等待前端监控面板接入...")
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[系统] 服务已关闭")
    except OSError as e:
        if "10048" in str(e):
            print("\n[错误] 端口被占用！请尝试修改 PORT = 8767")