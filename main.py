"""
QML-Advantage-Benchmarking: Quantum vs Classical Performance Comparison
=======================================================================
Benchmarks QAOA against classical brute-force for the MaxCut problem
across increasing graph sizes to identify the crossover regime.

Author: Pradeep (QML Researcher)
"""

import pennylane as qml
from pennylane import numpy as np
import networkx as nx
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os


# ============================================================
# Classical Exact Solver for MaxCut
# ============================================================
def maxcut_brute_force(graph):
    """
    Solve MaxCut exactly by brute-force enumeration.
    Returns (max_cut_value, best_partition, time_taken).
    """
    n = graph.number_of_nodes()
    best_cut = 0
    best_partition = None

    start = time.time()
    for i in range(2**n):
        partition = format(i, f'0{n}b')
        cut = 0
        for u, v in graph.edges():
            if partition[u] != partition[v]:
                cut += 1
        if cut > best_cut:
            best_cut = cut
            best_partition = partition
    elapsed = time.time() - start

    return best_cut, best_partition, elapsed


# ============================================================
# QAOA Implementation
# ============================================================
def qaoa_maxcut(graph, p_layers=1, n_steps=80):
    """
    Run QAOA for MaxCut on the given graph.
    Returns (best_cut_value, time_taken).
    """
    n = graph.number_of_nodes()
    edges = list(graph.edges())

    dev = qml.device("default.qubit", wires=n)

    # Cost unitary
    def cost_layer(gamma):
        for u, v in edges:
            qml.CNOT(wires=[u, v])
            qml.RZ(gamma, wires=v)
            qml.CNOT(wires=[u, v])

    # Mixer unitary
    def mixer_layer(beta):
        for i in range(n):
            qml.RX(2 * beta, wires=i)

    @qml.qnode(dev)
    def qaoa_circuit(params):
        gammas = params[:p_layers]
        betas = params[p_layers:]

        # Initial superposition
        for i in range(n):
            qml.Hadamard(wires=i)

        # QAOA layers
        for layer in range(p_layers):
            cost_layer(gammas[layer])
            mixer_layer(betas[layer])

        # Measure cost Hamiltonian
        # C = sum_{(u,v) in E} (1 - Z_u Z_v) / 2
        return [qml.expval(qml.PauliZ(u) @ qml.PauliZ(v)) for u, v in edges]

    def cost_function(params):
        zz_vals = qaoa_circuit(params)
        # MaxCut value = sum (1 - <Z_u Z_v>) / 2
        cut_val = sum((1 - zz) / 2 for zz in zz_vals)
        return -cut_val  # Negative because we minimize

    start = time.time()

    # Optimize
    params = np.random.uniform(0, 2 * np.pi, 2 * p_layers, requires_grad=True)
    optimizer = qml.GradientDescentOptimizer(stepsize=0.3)

    for step in range(n_steps):
        params = optimizer.step(cost_function, params)

    best_cost = -cost_function(params)
    elapsed = time.time() - start

    return float(best_cost), elapsed


# ============================================================
# Benchmarking Sweep
# ============================================================
def run_benchmark():
    """Run the full benchmarking sweep across graph sizes."""
    sizes = [4, 5, 6, 7, 8, 9, 10]
    edge_prob = 0.5
    seed = 42

    results = {
        'sizes': sizes,
        'classical_cuts': [],
        'classical_times': [],
        'qaoa_p1_cuts': [],
        'qaoa_p1_times': [],
        'qaoa_p2_cuts': [],
        'qaoa_p2_times': [],
        'approx_ratios_p1': [],
        'approx_ratios_p2': [],
    }

    print(f"\n{'N':>4}  {'C_exact':>8}  {'C_QAOA(p=1)':>12}  {'C_QAOA(p=2)':>12}  "
          f"{'AR(p=1)':>8}  {'AR(p=2)':>8}  {'t_class':>8}  {'t_QAOA':>8}")
    print("-" * 85)

    for n in sizes:
        np.random.seed(seed + n)
        G = nx.erdos_renyi_graph(n, edge_prob, seed=seed + n)

        # Make sure the graph has edges
        while G.number_of_edges() == 0:
            seed += 1
            G = nx.erdos_renyi_graph(n, edge_prob, seed=seed + n)

        # Classical exact
        exact_cut, _, c_time = maxcut_brute_force(G)
        results['classical_cuts'].append(exact_cut)
        results['classical_times'].append(c_time)

        # QAOA p=1
        qaoa_cut_p1, q_time_p1 = qaoa_maxcut(G, p_layers=1, n_steps=60)
        results['qaoa_p1_cuts'].append(qaoa_cut_p1)
        results['qaoa_p1_times'].append(q_time_p1)

        # QAOA p=2
        qaoa_cut_p2, q_time_p2 = qaoa_maxcut(G, p_layers=2, n_steps=80)
        results['qaoa_p2_cuts'].append(qaoa_cut_p2)
        results['qaoa_p2_times'].append(q_time_p2)

        ar_p1 = qaoa_cut_p1 / exact_cut if exact_cut > 0 else 0
        ar_p2 = qaoa_cut_p2 / exact_cut if exact_cut > 0 else 0
        results['approx_ratios_p1'].append(ar_p1)
        results['approx_ratios_p2'].append(ar_p2)

        print(f"{n:4d}  {exact_cut:8d}  {qaoa_cut_p1:12.2f}  {qaoa_cut_p2:12.2f}  "
              f"{ar_p1:8.4f}  {ar_p2:8.4f}  {c_time:8.4f}  {q_time_p2:8.2f}")

    return results


# ============================================================
# Plotting
# ============================================================
def plot_benchmark(results):
    """Generate benchmark visualization."""
    os.makedirs('results', exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sizes = results['sizes']

    # Plot 1: Cut values
    ax = axes[0]
    ax.plot(sizes, results['classical_cuts'], 'ko-', linewidth=2, markersize=7,
            label='Exact (Classical)')
    ax.plot(sizes, results['qaoa_p1_cuts'], 'b^--', linewidth=2, markersize=7,
            label='QAOA (p=1)')
    ax.plot(sizes, results['qaoa_p2_cuts'], 'rs--', linewidth=2, markersize=7,
            label='QAOA (p=2)')
    ax.set_xlabel('Graph Size (# Nodes)', fontsize=13)
    ax.set_ylabel('MaxCut Value', fontsize=13)
    ax.set_title('Solution Quality', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Plot 2: Approximation ratio
    ax = axes[1]
    ax.plot(sizes, results['approx_ratios_p1'], 'b^-', linewidth=2, markersize=7,
            label='QAOA (p=1)')
    ax.plot(sizes, results['approx_ratios_p2'], 'rs-', linewidth=2, markersize=7,
            label='QAOA (p=2)')
    ax.axhline(y=0.8785, color='gray', linestyle=':', linewidth=1.5,
               label='Goemans-Williamson bound')
    ax.set_xlabel('Graph Size (# Nodes)', fontsize=13)
    ax.set_ylabel('Approximation Ratio', fontsize=13)
    ax.set_title('QAOA Approximation Ratio', fontsize=14)
    ax.set_ylim(0.4, 1.1)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Plot 3: Runtime comparison
    ax = axes[2]
    ax.semilogy(sizes, results['classical_times'], 'ko-', linewidth=2, markersize=7,
                label='Classical (Brute-Force)')
    ax.semilogy(sizes, results['qaoa_p1_times'], 'b^--', linewidth=2, markersize=7,
                label='QAOA Simulator (p=1)')
    ax.semilogy(sizes, results['qaoa_p2_times'], 'rs--', linewidth=2, markersize=7,
                label='QAOA Simulator (p=2)')
    ax.set_xlabel('Graph Size (# Nodes)', fontsize=13)
    ax.set_ylabel('Runtime (seconds, log scale)', fontsize=13)
    ax.set_title('Runtime Scaling (Crossover Regime)', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which='both')

    plt.suptitle('Quantum vs Classical: MaxCut Benchmarking', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig('results/crossover_benchmark.png', dpi=150, bbox_inches='tight')
    print(f"\n✅ Plot saved to results/crossover_benchmark.png")
    plt.close()


# ============================================================
# Main
# ============================================================
def main():
    print("🔬 Quantum vs Classical Benchmarking: MaxCut Problem")
    print("=" * 60)
    print("  Classical: Brute-force exact solver (O(2^n))")
    print("  Quantum:   QAOA with p=1 and p=2 layers")
    print("  Problem:   MaxCut on random Erdős-Rényi graphs")

    results = run_benchmark()

    print(f"\n{'='*60}")
    print("📊 Summary:")
    avg_ar_p1 = np.mean(results['approx_ratios_p1'])
    avg_ar_p2 = np.mean(results['approx_ratios_p2'])
    print(f"  Average approximation ratio (p=1): {avg_ar_p1:.4f}")
    print(f"  Average approximation ratio (p=2): {avg_ar_p2:.4f}")
    print(f"  Classical runtime for N=10: {results['classical_times'][-1]:.4f}s")
    print(f"  QAOA (p=2) runtime for N=10: {results['qaoa_p2_times'][-1]:.2f}s")
    print(f"{'='*60}")

    plot_benchmark(results)


if __name__ == "__main__":
    main()
