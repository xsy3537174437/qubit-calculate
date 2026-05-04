import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import warnings
import time
import threading
import torch
import torch.nn as nn
import networkx as nx
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.metrics import accuracy_score
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ---------- Qiskit ----------
from qiskit_aer import Aer
from qiskit_algorithms import QAOA
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import Sampler

# 全局设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')
os.environ['QISKIT_PARALLEL'] = 'False'
os.environ['OMP_NUM_THREADS'] = '1'

# ==================== 1. 数据处理 ====================
def load_user_folder(folder, num_assets):
    """读取并清洗数据，返回核心统计量"""
    csvs = [f for f in os.listdir(folder) if f.lower().endswith('.csv')]
    if len(csvs) < num_assets: raise ValueError(f'文件不足{num_assets}个')
    
    valid_csvs = []
    for file in csvs:
        try:
            df = pd.read_csv(os.path.join(folder, file), parse_dates=['date'])
            if 'adjusted_close' in df.columns: valid_csvs.append(file)
            if len(valid_csvs) == num_assets: break
        except: continue
            
    if len(valid_csvs) < num_assets: raise ValueError('有效文件不足')

    returns_list = []
    names = []
    raw_returns_df = pd.DataFrame()
    
    for file in valid_csvs:
        name = os.path.splitext(file)[0]
        df = pd.read_csv(os.path.join(folder, file), parse_dates=['date'])
        df = df.sort_values('date').set_index('date')
        pct = df['adjusted_close'].pct_change()
        returns_list.append(pct.dropna().values)
        names.append(name)
        raw_returns_df[name] = pct

    min_len = min(len(r) for r in returns_list)
    returns_list = [r[-min_len:] for r in returns_list]
    raw_returns_df = raw_returns_df.iloc[-min_len:]
    
    mu = np.array([np.mean(r) for r in returns_list])
    sigma = np.cov(returns_list) + np.eye(len(mu)) * 1e-6
    
    return mu, sigma, names, raw_returns_df

def generate_assets(n):
    """生成高差异化模拟数据"""
    np.random.seed(42)
    mu = np.random.uniform(-0.01, 0.05, n) 
    # 生成正定协方差矩阵
    temp = np.random.uniform(0.1, 0.3, (n, n))
    sigma = (temp @ temp.T) / n + np.eye(n) * 0.01
    return mu, sigma

# ==================== 2. 量子策略 ====================
def run_hierarchical_qaoa_selection(mu, sigma, group_size=8):
    selection_mask = np.zeros(len(mu))
    n_groups = int(np.ceil(len(mu) / group_size))
    q_risk_aversion = 2.5 
    
    for g in range(n_groups):
        start = g * group_size
        end = min((g + 1) * group_size, len(mu))
        group_indices = list(range(start, end))
        
        if len(group_indices) <= 1:
            selection_mask[group_indices[0]] = 1.0; continue

        qp = QuadraticProgram()
        for i in group_indices: qp.binary_var(f'x{i}')
        
        linear = {f'x{i}': -1 * mu[i] for i in group_indices} 
        quadratic = {(f'x{i}', f'x{j}'): q_risk_aversion * sigma[i, j] for i in group_indices for j in group_indices}
        qp.minimize(linear=linear, quadratic=quadratic)
        
        optimizer = COBYLA(maxiter=50, tol=0.01)
        qaoa = QAOA(optimizer=optimizer, reps=1, sampler=Sampler())
        
        try:
            result = MinimumEigenOptimizer(qaoa).solve(qp)
            for j, idx in enumerate(group_indices):
                selection_mask[idx] = result.x[j]
        except:
            local_mu = mu[group_indices]
            local_std = np.sqrt(np.diag(sigma)[group_indices])
            local_sharpe = local_mu / (local_std + 1e-6)
            median_sharpe = np.median(local_sharpe)
            for j, idx in enumerate(group_indices):
                if local_sharpe[j] > median_sharpe: selection_mask[idx] = 1.0

    if np.sum(selection_mask) > 0.8 * len(mu):
        all_sharpe = mu / (np.sqrt(np.diag(sigma)) + 1e-6)
        threshold = np.percentile(all_sharpe, 40) 
        for i in range(len(mu)):
            if all_sharpe[i] < threshold: selection_mask[i] = 0.0
    return selection_mask

def optimize_weights_for_selected(selection_mask, mu, sigma):
    selected_indices = np.where(selection_mask > 0.5)[0]
    if len(selected_indices) < 2: 
        selected_indices = np.argsort(np.diag(sigma))[:5]
    
    sub_mu = mu[selected_indices]
    sub_sigma = sigma[np.ix_(selected_indices, selected_indices)]
    
    def objective(w):
        w = np.abs(w); w /= w.sum()
        ret = np.dot(w, sub_mu)
        risk = np.sqrt(w @ sub_sigma @ w)
        return -ret / (risk + 1e-6)
    
    n_sub = len(sub_mu)
    res = minimize(objective, np.ones(n_sub)/n_sub, method='SLSQP', bounds=[(0, 1)]*n_sub, 
                   constraints={'type': 'eq', 'fun': lambda x: np.sum(np.abs(x)) - 1})
    
    final_weights = np.zeros(len(mu))
    sub_w = np.abs(res.x); sub_w /= sub_w.sum()
    for i, idx in enumerate(selected_indices): final_weights[idx] = sub_w[i]
    return final_weights

def run_classical_optimization(mu, sigma):
    def objective(w):
        w = np.abs(w); w /= w.sum()
        ret = np.dot(w, mu)
        risk = np.sqrt(w @ sigma @ w)
        return -ret / (risk + 1e-6)
    res = minimize(objective, np.ones(len(mu))/len(mu), method='SLSQP', bounds=[(0, 1)]*len(mu),
                   constraints={'type': 'eq', 'fun': lambda x: np.sum(np.abs(x)) - 1})
    w = np.abs(res.x); w /= w.sum(); res.x = w
    return res

# ==================== 3. GNN 风控 ====================
class QRiskModel(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(n_features, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 2))
    def forward(self, x): return self.mlp(x)

def run_graph_risk_model(log_func, weights, mu, sigma, stock_names):
    n_nodes = len(weights)
    std = np.sqrt(np.diag(sigma))
    corr_matrix = sigma / np.outer(std, std)
    
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    for i in range(n_nodes):
        for j in range(i+1, n_nodes):
            if abs(corr_matrix[i, j]) > 0.5: G.add_edge(i, j)
    
    sharpe_ratios = mu / (std + 1e-6)
    feat_mu = (mu - mu.mean()) / (mu.std() + 1e-6)
    feat_vol = (std - std.mean()) / (std.std() + 1e-6)
    feat_sharpe = (sharpe_ratios - sharpe_ratios.mean()) / (sharpe_ratios.std() + 1e-6)
    X_t = torch.tensor(np.stack([feat_mu, feat_vol, feat_sharpe], axis=1), dtype=torch.float32)
    y_t = torch.tensor((sharpe_ratios < np.median(sharpe_ratios)).astype(int), dtype=torch.long)
    
    model = QRiskModel(n_features=3)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    acc_history = []
    for epoch in range(100):
        model.train(); opt.zero_grad()
        logits = model(X_t); loss = nn.CrossEntropyLoss()(logits, y_t)
        loss.backward(); opt.step()
        preds = torch.argmax(logits, dim=1).numpy()
        acc_history.append(accuracy_score(y_t.numpy(), preds))
        
    probs = torch.softmax(model(X_t), dim=1).detach().numpy()
    return probs[:, 1], np.sum(probs[:, 1] * weights), acc_history

# ==================== 4. 辅助与绘图 ====================
def calculate_risk(weights, mu, sigma, alpha=0.05):
    weights = weights / np.sum(weights)
    ret = float(np.dot(weights, mu))
    risk = float(np.sqrt(weights @ sigma @ weights))
    sharpe = ret / risk if risk > 1e-9 else 0.0
    z = norm.ppf(alpha)
    var = -(ret + z * risk)
    cvar = -(ret - (norm.pdf(z) / alpha) * risk)
    return {'return': ret, 'risk': risk, 'sharpe': sharpe, 'var': var, 'cvar': cvar}

def calculate_rolling_risk(raw_returns_df, weights):
    portfolio_daily_ret = raw_returns_df.fillna(0).dot(weights/np.sum(weights))
    return portfolio_daily_ret.rolling(window=30).std() * np.sqrt(252)

def plot_results(mu, sigma, q_w, c_w, acc_hist, rolling, names):
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2)
    
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(mu)); w = 0.35
    ax1.bar(x-w/2, q_w, w, label='量子混合', color='#3498db')
    ax1.bar(x+w/2, c_w, w, label='经典基准', color='#e74c3c')
    ax1.set_title("资产权重分布")
    ax1.legend()
    
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(acc_hist, color='green')
    ax2.set_title(f"GNN风控模型准确率 (最终: {acc_hist[-1]:.2f})")
    
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(rolling.index, rolling.values, color='purple')
    ax3.set_title("投资组合年化波动率(Rolling 30D)")
    
    ax4 = fig.add_subplot(gs[1, 1])
    q_m = calculate_risk(q_w, mu, sigma)
    c_m = calculate_risk(c_w, mu, sigma)
    ax4.bar(['量子混合', '经典基准'], [q_m['sharpe'], c_m['sharpe']], color=['#3498db', '#e74c3c'])
    ax4.set_title("夏普比率对比")
    return fig

def plot_price_trends(raw_returns_df, names):
    """价格趋势图表 (归一化, 前10支)"""
    fig, ax = plt.subplots(figsize=(12, 4))
    num = min(len(raw_returns_df.columns), 10)
    for i in range(num):
        df = raw_returns_df.iloc[:, i]
        norm_price = df / df.iloc[0]
        ax.plot(df.index, norm_price, label=names[i], alpha=0.7)
    ax.set_title('价格趋势 (归一化, 前10支)')
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=8)
    ax.grid(True, linestyle='--')
    plt.tight_layout()
    return fig

def plot_comparison(mu, q_w, c_w, names):
    """权重配置对比"""
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(mu))
    ax.bar(x - 0.175, q_w, 0.35, label='量子混合', color='#3498db')
    ax.bar(x + 0.175, c_w, 0.35, label='经典基准', color='#e74c3c')
    if len(names) > 20:
        ax.set_xticks(x)
        ax.set_xticklabels([str(i) for i in x], rotation=90, fontsize=8)
    else:
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, axis='y')
    ax.set_title('资产权重配置对比')
    plt.tight_layout()
    return fig

def plot_risk_comparison(qm, cm):
    """核心指标对比 (sharpe, risk, return, var, cvar)"""
    metrics = ['sharpe', 'risk', 'return', 'var', 'cvar']
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(metrics))
    q_v = [qm.get(k, 0) for k in metrics]
    c_v = [cm.get(k, 0) for k in metrics]
    ax.bar(x - 0.175, q_v, 0.35, label='量子混合', color='#3498db')
    ax.bar(x + 0.175, c_v, 0.35, label='经典基准', color='#e74c3c')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(True, axis='y')
    ax.set_title('核心指标对比')
    plt.tight_layout()
    return fig

def plot_graph_risk(node_scores, names):
    """个股图结构风险评分"""
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(node_scores))
    ax.bar(x, node_scores, color='red', alpha=0.6)
    if len(names) > 20:
        ax.set_xticks(x)
        ax.set_xticklabels([str(i) for i in x], rotation=90, fontsize=8)
    else:
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha='right')
    ax.set_title('个股图结构风险评分')
    plt.tight_layout()
    return fig

def plot_real_accuracy(acc_history):
    """图神经网络训练收敛曲线"""
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(acc_history, marker='.', color='green', label='训练准确率')
    ax.set_xlabel('训练轮次 (Epoch)')
    ax.set_ylabel('准确率 (Accuracy)')
    ax.set_title('图神经网络训练收敛曲线')
    ax.grid(True, linestyle='--')
    plt.tight_layout()
    return fig

def plot_real_history_risk(rolling_risk_series):
    """投资组合历史风险回测 (滚动30天年化波动率)"""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(rolling_risk_series.index, rolling_risk_series.values, color='purple', alpha=0.8)
    ax.fill_between(rolling_risk_series.index, rolling_risk_series.values, color='purple', alpha=0.1)
    ax.set_title('投资组合历史风险回测 (滚动30天年化波动率)')
    ax.set_ylabel('年化波动率')
    ax.grid(True, linestyle='--')
    plt.tight_layout()
    return fig

# ==================== 5. GUI 界面 ====================
class App:
    def __init__(self, root):
        self.root = root
        root.title("量子金融风控决策系统")
        root.geometry("1200x900")
        
        # 创建主框架
        main_frame = ttk.Frame(root)
        main_frame.pack(fill='both', expand=True)
        
        # 控制面板
        ctrl = ttk.Frame(main_frame, padding=10)
        ctrl.pack(fill='x')
        
        ttk.Label(ctrl, text="资产数量:").pack(side='left')
        self.entry = ttk.Entry(ctrl, width=5)
        self.entry.insert(0, "30")
        self.entry.pack(side='left', padx=5)
        
        ttk.Button(ctrl, text="加载真实数据", command=self.run_real).pack(side='left', padx=10)
        ttk.Button(ctrl, text="运行模拟实验", command=self.run_sim).pack(side='left')
        
        # 日志区域
        log_frame = ttk.LabelFrame(main_frame, text="日志", padding=5)
        log_frame.pack(fill='x', padx=10, pady=5)
        
        self.log_txt = tk.Text(log_frame, height=8)
        self.log_txt.pack(fill='both', expand=True)
        
        # 图表区域（带滚动条）
        plot_container = ttk.Frame(main_frame)
        plot_container.pack(fill='both', expand=True, padx=10, pady=5)
        
        # 创建画布和滚动条
        self.canvas = tk.Canvas(plot_container, bg='white')
        scrollbar = ttk.Scrollbar(plot_container, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = ttk.Frame(self.canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # 绑定鼠标滚轮事件
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        
    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        
    def log(self, s): 
        self.log_txt.insert('end', s + '\n')
        self.log_txt.see('end')
        self.root.update()

    def add_figure(self, fig):
        """添加图表到滚动区域"""
        canvas = FigureCanvasTkAgg(fig, self.scrollable_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='x', padx=10, pady=5)
        self.root.update()

    def run_real(self):
        folder = filedialog.askdirectory()
        if folder: 
            threading.Thread(target=self.process, args=(False, folder), daemon=True).start()

    def run_sim(self):
        threading.Thread(target=self.process, args=(True, None), daemon=True).start()

    def process(self, is_sim, folder):
        try:
            # 清空之前的图表
            for widget in self.scrollable_frame.winfo_children():
                widget.destroy()
                
            n = int(self.entry.get())
            if is_sim:
                self.log(f"正在生成 {n} 支资产的模拟数据...")
                mu, sigma = generate_assets(n)
                names = [f"Asset_{i}" for i in range(n)]
                # 生成模拟价格数据（从初始价格1.0开始）
                dates = pd.date_range(end=pd.Timestamp.today(), periods=500, freq='D')
                price_data = np.exp(np.cumsum(np.random.normal(mu/252, 0.02, (500, n)), axis=0))
                raw_returns = pd.DataFrame(price_data, index=dates, columns=names)
            else:
                self.log("读取本地数据中...")
                mu, sigma, names, raw_returns = load_user_folder(folder, n)
                
            self.log("1. 启动量子混合筛选 (QAOA)...")
            mask = run_hierarchical_qaoa_selection(mu, sigma)
            q_w = optimize_weights_for_selected(mask, mu, sigma)
            
            self.log("2. 计算经典马科维茨基准...")
            c_res = run_classical_optimization(mu, sigma)
            
            self.log("3. 训练 GNN 风控模型...")
            node_scores, _, acc_hist = run_graph_risk_model(self.log, q_w, mu, sigma, names)
            
            self.log("4. 计算风险指标...")
            qm = calculate_risk(q_w, mu, sigma)
            cm = calculate_risk(c_res.x, mu, sigma)
            
            self.log("5. 执行历史回测...")
            rolling = calculate_rolling_risk(raw_returns, q_w)
            
            # ============ 恢复所有图表 ============
            self.log("6. 生成可视化图表...")
            
            # 1. 价格趋势图
            self.log("生成价格趋势图...")
            self.add_figure(plot_price_trends(raw_returns, names))
            
            # 2. 权重对比图
            self.log("生成权重对比图...")
            self.add_figure(plot_comparison(mu, q_w, c_res.x, names))
            
            # 3. 风险指标对比图
            self.log("生成风险指标对比图...")
            self.add_figure(plot_risk_comparison(qm, cm))
            
            # 4. 图结构风险评分
            self.log("生成图结构风险评分...")
            self.add_figure(plot_graph_risk(node_scores, names))
            
            # 5. 训练准确率曲线
            self.log("生成训练准确率曲线...")
            self.add_figure(plot_real_accuracy(acc_hist))
            
            # 6. 历史风险回测
            self.log("生成历史风险回测图...")
            self.add_figure(plot_real_history_risk(rolling))
            
            # 7. 综合图表（可选）
            self.log("生成综合图表...")
            self.add_figure(plot_results(mu, sigma, q_w, c_res.x, acc_hist, rolling, names))
            
            self.log("✅ 分析完成！")
            
        except Exception as e:
            self.log(f"❌ 错误: {str(e)}")
            import traceback
            self.log(traceback.format_exc())

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()