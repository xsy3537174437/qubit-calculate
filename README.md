# qubit-calculate
Developed by Eric Xing, this cutting-edge quantum finance framework integrates VQE, Hierarchical QAOA, and Quantum Graph Neural Networks (QGNN). It delivers highly optimized asset allocation strategies while strictly controlling extreme market risks based on Conditional Value at Risk (CVaR).
# Quantum Finance Risk Control Decision System
**Intelligent Asset Allocation via Hierarchical QAOA and QGNN**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)]()
[![Qiskit](https://img.shields.io/badge/Quantum-Qiskit-purple.svg)]()
[![PyTorch](https://img.shields.io/badge/DeepLearning-PyTorch-red.svg)]()

> **Developer:** Eric Xing
> **Organization:** Xinghuan Liangzhi (Chongqing) Quantum Technology Co., Ltd.
> **Target:** The 15th "Challenge Cup" National College Student Business Plan Competition

*(Scroll down for the Chinese version / 向下滚动查看中文版本)*

## 📖 Overview
This repository contains the source code for a comprehensive Quantum Finance Risk Control Decision System featuring a Tkinter-based Graphical User Interface (GUI). The system tackles complex combinatorial optimization problems in modern asset management by integrating quantum computing methodologies with deep learning. 

## ✨ Core Technologies
*   **Hierarchical QAOA Optimization:** The system utilizes `qiskit_algorithms.QAOA` with a `COBYLA` optimizer to perform hierarchical quantum asset selection. It processes assets in groups to overcome hardware limitations and escape local optima.
*   **Quantum Graph Neural Network (QGNN) Risk Modeling:** A PyTorch-based neural network (`QRiskModel`) analyzes risk by constructing an asset dependency graph using `networkx`, evaluating correlations to predict market risk probabilities.
*   **Comprehensive Risk Metrics:** The system calculates and compares multiple financial indicators, including Return, Risk, Sharpe Ratio, Value at Risk (VaR), and Conditional Value at Risk (CVaR).
*   **Interactive GUI:** Built with `tkinter`, the application provides a visual dashboard for users to either load real-world CSV market data or generate highly differentiated simulated datasets. 
*   **Rich Visualizations:** The system automatically generates multiple interactive charts using `matplotlib`, including price trends, weight distribution comparisons (Quantum vs. Classical), risk indicator analysis, and rolling 30-day annualized volatility.

## 🚀 Quick Start
### 1. Requirements
Ensure you have Python installed, then install the required dependencies:
```bash
pip install numpy pandas matplotlib scipy scikit-learn torch networkx qiskit qiskit-aer qiskit-optimization qiskit-algorithms
