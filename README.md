# QML-Advantage-Benchmarking

## Benchmarking Quantum vs Classical: Finding the Crossover Regime

This project benchmarks the performance of the **Quantum Approximate Optimization Algorithm (QAOA)** against a **classical brute-force solver** on the **MaxCut** combinatorial optimization problem.

The goal is to identify the "crossover regime" — the problem size at which classical methods begin to struggle while quantum approaches maintain performance.

---

## 🧪 Problem: MaxCut

Given a graph G = (V, E), the MaxCut problem asks: what is the maximum number of edges that can be cut by partitioning the vertices into two sets?

This is an **NP-hard** problem and one of the canonical benchmarks for quantum optimization.

---

## 🚀 Features

- **Classical exact solver** using brute-force enumeration
- **QAOA implementation** using PennyLane with 1 and 2 layers
- Comparison across **increasing graph sizes** (4 to 12 nodes)
- **Approximation ratio** tracking (QAOA solution / optimal solution)
- **Runtime comparison** showing classical exponential scaling vs QAOA
- Visualization of the crossover regime

## 📦 Requirements
```bash
pip install -r requirements.txt
```

## ▶️ Usage
```bash
python main.py
```

## 📊 Output
- Console: benchmarking results table
- Plots: `results/crossover_benchmark.png`

## 🔬 Relevance
Demonstrates:
- **Benchmarking quantum vs classical** methods
- **QAOA** implementation for combinatorial optimization
- Understanding of the **crossover regime** for quantum advantage
- Practical quantum computing performance analysis

## 📄 License
MIT License
