"""
Enhanced Dynamic Traffic Routing using Ant Colony Optimization (ACO)

This enhanced version includes:
- Real-time probability distribution visualization for ant decisions
- Heatmap showing edge selection probabilities
- Statistics panel showing convergence metrics
- Animated probability bars for current ant movements
- Enhanced graph generation with better connectivity

Dependencies:
- networkx
- numpy
- matplotlib

Install dependencies:
    pip install networkx numpy matplotlib

Usage:
    python enhanced_aco_traffic_routing.py
"""

import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Any, Optional
from collections import defaultdict

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

# ----------------------------- PARAMETERS ---------------------------------
NUM_NODES = 20
AVG_DEGREE = 3
SEED = None  # Set to None for random seed each run, or use integer for reproducible results

# Dynamic source/target selection
USE_RANDOM_SOURCE_TARGET = True  # If True, randomly select source and target each run
SOURCE = 0
TARGET = 19

# ACO parameters
NUM_ANTS = 50
ALPHA = 1.0           # pheromone importance
BETA = 2.5            # heuristic importance (1/distance)
RHO = 0.1             # pheromone evaporation rate
Q = 1.0               # pheromone deposit factor
INITIAL_PHER = 1.0
ANT_STEPS_LIMIT = 200
ITERATIONS = 100

# Dynamics
EDGE_CONGESTION_PROB = 0.15
CONGESTION_MAG = 3.0
CONGESTION_DURATION = (3, 10)

# Visualization
DRAW_EVERY = 2
FIGSIZE = (18, 10)
SHOW_PROBABILITY_HEATMAP = True
SHOW_STATISTICS = True

# Initialize random seed
if SEED is not None:
    random.seed(SEED)
    np.random.seed(SEED)
else:
    # Use time-based seed for different results each run
    seed = int(time.time() * 1000) % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    print(f"Using random seed: {seed}")

# ----------------------------- HELPERS -----------------------------------
@dataclass
class EdgeState:
    base_cost: float
    congested: bool = False
    remaining_duration: int = 0
    selection_count: int = 0  # Track how many times this edge was selected


@dataclass
class IterationStats:
    iteration: int
    best_cost: float
    avg_cost: float
    success_rate: float
    paths_found: int
    avg_path_length: float
    pheromone_variance: float


class DynamicNetwork:
    """Represents a graph whose edge costs change over time due to simulated congestion."""

    def __init__(self, graph: nx.Graph = None):
        if graph is None:
            self.G = self._generate_random_graph(NUM_NODES, AVG_DEGREE)
        else:
            self.G = graph.copy()

        self.edge_state: Dict[Tuple[int, int], EdgeState] = {}
        for (u, v, data) in self.G.edges(data=True):
            cost = data.get("weight", random.uniform(1.0, 10.0))
            self.edge_state[self._key(u, v)] = EdgeState(base_cost=float(cost))
            self.G[u][v]["base_weight"] = float(cost)

    def _generate_random_graph(self, n: int, avg_degree: int) -> nx.Graph:
        p = min(0.95, (avg_degree / max(1, n - 1)))
        G = nx.erdos_renyi_graph(n, p)
        
        # Ensure connectivity
        if not nx.is_connected(G):
            components = list(nx.connected_components(G))
            for i in range(1, len(components)):
                a = random.choice(list(components[0]))
                b = random.choice(list(components[i]))
                G.add_edge(a, b)
        
        # Assign random weights (different each time)
        for u, v in G.edges():
            G[u][v]["weight"] = random.uniform(1.0, 10.0)
        return G

    def _key(self, u, v):
        return (min(u, v), max(u, v))

    def current_cost(self, u, v) -> float:
        st = self.edge_state[self._key(u, v)]
        if st.congested:
            return st.base_cost * CONGESTION_MAG
        return st.base_cost

    def neighbors(self, node: int) -> List[int]:
        return list(self.G.neighbors(node))

    def step_dynamics(self):
        """Update congestion status for edges randomly."""
        for key, st in self.edge_state.items():
            if st.congested:
                st.remaining_duration -= 1
                if st.remaining_duration <= 0:
                    st.congested = False
                    st.remaining_duration = 0
            else:
                if random.random() < EDGE_CONGESTION_PROB:
                    st.congested = True
                    st.remaining_duration = random.randint(*CONGESTION_DURATION)


class AntColonyOptimizer:
    def __init__(self, network: DynamicNetwork):
        self.net = network
        self.pheromone: Dict[Tuple[int, int], float] = {}
        for (u, v) in self.net.G.edges():
            self.pheromone[self.net._key(u, v)] = INITIAL_PHER
        
        # Statistics tracking
        self.edge_probabilities: Dict[Tuple[int, int], List[float]] = defaultdict(list)
        self.iteration_stats: List[IterationStats] = []

    def _heuristic(self, u: int, v: int) -> float:
        cost = self.net.current_cost(u, v)
        return 1.0 / (cost + 1e-9)

    def _compute_probabilities(self, current: int, visited: set) -> Dict[int, float]:
        """Compute and return selection probabilities for all neighbors."""
        nbrs = [n for n in self.net.neighbors(current) if n not in visited]
        if not nbrs:
            return {}
        
        weights = []
        for n in nbrs:
            edge = self.net._key(current, n)
            tau = self.pheromone[edge] ** ALPHA
            eta = self._heuristic(current, n) ** BETA
            weights.append(tau * eta)
        
        s = sum(weights)
        if s == 0:
            return {n: 1.0/len(nbrs) for n in nbrs}
        
        return {n: w/s for n, w in zip(nbrs, weights)}

    def _choose_next(self, current: int, visited: set) -> Tuple[Optional[int], Dict[int, float]]:
        """Choose next node and return probabilities."""
        probs = self._compute_probabilities(current, visited)
        if not probs:
            return None, {}
        
        nodes = list(probs.keys())
        probabilities = list(probs.values())
        chosen = random.choices(nodes, weights=probabilities, k=1)[0]
        
        # Track edge selection
        edge = self.net._key(current, chosen)
        self.net.edge_state[edge].selection_count += 1
        
        return chosen, probs

    def _path_cost(self, path: List[int]) -> float:
        cost = 0.0
        for i in range(len(path) - 1):
            cost += self.net.current_cost(path[i], path[i + 1])
        return cost

    def run_iteration(self, source: int, target: int) -> Tuple[Optional[List[int]], float, Dict]:
        """Run one ACO epoch with detailed statistics."""
        all_paths = []
        all_costs = []
        all_decisions = []  # Track decision probabilities

        for ant_idx in range(NUM_ANTS):
            path = [source]
            visited = {source}
            steps = 0
            ant_decisions = []
            
            while path[-1] != target and steps < ANT_STEPS_LIMIT:
                nxt, probs = self._choose_next(path[-1], visited)
                if nxt is None:
                    break
                
                ant_decisions.append((path[-1], probs))
                path.append(nxt)
                visited.add(nxt)
                steps += 1

            if path[-1] == target:
                c = self._path_cost(path)
                all_paths.append(path)
                all_costs.append(c)
                all_decisions.append(ant_decisions)

        # Evaporate
        for edge in self.pheromone:
            self.pheromone[edge] *= (1.0 - RHO)

        # Deposit
        for path, cost in zip(all_paths, all_costs):
            deposit = Q / (cost + 1e-9)
            for i in range(len(path) - 1):
                e = self.net._key(path[i], path[i + 1])
                self.pheromone[e] += deposit

        # Compute statistics
        stats_dict = {
            'paths_found': len(all_paths),
            'success_rate': len(all_paths) / NUM_ANTS,
            'decisions': all_decisions
        }
        
        if all_paths:
            best_idx = int(np.argmin(all_costs))
            stats_dict['best_path'] = all_paths[best_idx]
            stats_dict['best_cost'] = all_costs[best_idx]
            stats_dict['avg_cost'] = np.mean(all_costs)
            stats_dict['avg_path_length'] = np.mean([len(p) for p in all_paths])
        else:
            stats_dict['best_path'] = None
            stats_dict['best_cost'] = float("inf")
            stats_dict['avg_cost'] = float("inf")
            stats_dict['avg_path_length'] = 0

        # Pheromone variance
        stats_dict['pheromone_variance'] = np.var(list(self.pheromone.values()))

        return stats_dict['best_path'], stats_dict['best_cost'], stats_dict

    def get_best_path_from_pheromone(self, source: int, target: int) -> Tuple[Optional[List[int]], float]:
        """Greedy path following highest pheromone + heuristic."""
        current = source
        path = [current]
        visited = {current}
        
        for _ in range(len(self.net.G.nodes()) * 2):
            probs = self._compute_probabilities(current, visited)
            if not probs:
                break
            
            # Choose best
            best_node = max(probs.keys(), key=lambda n: probs[n])
            current = best_node
            path.append(current)
            visited.add(current)
            
            if current == target:
                break
        
        if path[-1] != target:
            return None, float("inf")
        return path, self._path_cost(path)


# ----------------------------- VISUALIZATION ------------------------

def draw_enhanced_visualization(fig, axes, net: DynamicNetwork, aco: AntColonyOptimizer, 
                                best_path: List[int], iteration: int, stats_dict: Dict):
    """Draw comprehensive visualization with probabilities and statistics."""
    ax_graph, ax_prob, ax_stats, ax_heatmap = axes
    
    # Clear axes
    for ax in axes:
        ax.clear()
    
    G = net.G
    pos = nx.spring_layout(G, seed=SEED, k=0.5, iterations=50)
    
    # ===== MAIN GRAPH =====
    # Draw nodes
    node_colors = ['lightgreen' if n == SOURCE else 'lightcoral' if n == TARGET else 'lightblue' 
                   for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_size=300, ax=ax_graph, node_color=node_colors, 
                          edgecolors='black', linewidths=1.5)
    
    # Draw edges with pheromone-based widths and congestion colors
    max_ph = max(aco.pheromone.values()) if aco.pheromone else 1.0
    edges = G.edges()
    widths = []
    colors = []
    
    for (u, v) in edges:
        key = net._key(u, v)
        ph = aco.pheromone.get(key, INITIAL_PHER)
        widths.append(0.5 + 5.0 * (ph / max_ph))
        st = net.edge_state[key]
        colors.append('red' if st.congested else 'gray')
    
    nx.draw_networkx_edges(G, pos, edgelist=edges, width=widths, edge_color=colors, 
                          ax=ax_graph, alpha=0.6)
    
    # Draw best path
    if best_path and len(best_path) > 1:
        path_edges = [(best_path[i], best_path[i + 1]) for i in range(len(best_path) - 1)]
        nx.draw_networkx_edges(G, pos, edgelist=path_edges, width=4, edge_color='blue', 
                              ax=ax_graph, alpha=0.9)
    
    nx.draw_networkx_labels(G, pos, ax=ax_graph, font_size=9, font_weight='bold')
    
    ax_graph.set_title(f'Iteration {iteration} | Network State (red=congested, blue=best path)', 
                       fontsize=12, fontweight='bold')
    ax_graph.axis('off')
    
    # ===== PROBABILITY DISTRIBUTION =====
    if best_path and len(best_path) > 1:
        # Show probabilities for edges in best path
        edge_probs = []
        edge_labels = []
        
        for i in range(len(best_path) - 1):
            u, v = best_path[i], best_path[i + 1]
            probs = aco._compute_probabilities(u, {best_path[j] for j in range(i)})
            if v in probs:
                edge_probs.append(probs[v])
                edge_labels.append(f'{u}→{v}')
        
        if edge_probs:
            y_pos = np.arange(len(edge_labels))
            bars = ax_prob.barh(y_pos, edge_probs, color='steelblue', alpha=0.7)
            ax_prob.set_yticks(y_pos)
            ax_prob.set_yticklabels(edge_labels, fontsize=8)
            ax_prob.set_xlabel('Selection Probability', fontsize=10)
            ax_prob.set_title('Edge Selection Probabilities\n(Best Path)', fontsize=11, fontweight='bold')
            ax_prob.set_xlim(0, 1)
            ax_prob.grid(axis='x', alpha=0.3)
            
            # Add value labels
            for i, (bar, prob) in enumerate(zip(bars, edge_probs)):
                ax_prob.text(prob + 0.02, i, f'{prob:.3f}', va='center', fontsize=8)
    else:
        ax_prob.text(0.5, 0.5, 'No path found', ha='center', va='center', 
                    transform=ax_prob.transAxes, fontsize=12)
        ax_prob.axis('off')
    
    # ===== STATISTICS PANEL =====
    stats_text = f"""
    === Iteration Statistics ===
    
    Iteration: {iteration}/{ITERATIONS}
    
    Paths Found: {stats_dict['paths_found']}/{NUM_ANTS}
    Success Rate: {stats_dict['success_rate']*100:.1f}%
    
    Best Cost: {stats_dict['best_cost']:.3f}
    Avg Cost: {stats_dict['avg_cost']:.3f}
    Avg Path Length: {stats_dict['avg_path_length']:.1f}
    
    Pheromone Variance: {stats_dict['pheromone_variance']:.3f}
    
    Congested Edges: {sum(1 for st in net.edge_state.values() if st.congested)}
    Total Edges: {len(net.edge_state)}
    """
    
    ax_stats.text(0.05, 0.95, stats_text, transform=ax_stats.transAxes, 
                 fontsize=10, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax_stats.axis('off')
    
    # ===== PHEROMONE HEATMAP =====
    # Create adjacency matrix for pheromone levels
    n_nodes = len(G.nodes())
    pheromone_matrix = np.zeros((n_nodes, n_nodes))
    
    for (u, v), ph in aco.pheromone.items():
        pheromone_matrix[u, v] = ph
        pheromone_matrix[v, u] = ph
    
    im = ax_heatmap.imshow(pheromone_matrix, cmap='YlOrRd', aspect='auto', interpolation='nearest')
    ax_heatmap.set_title('Pheromone Intensity Heatmap', fontsize=11, fontweight='bold')
    ax_heatmap.set_xlabel('Node', fontsize=10)
    ax_heatmap.set_ylabel('Node', fontsize=10)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax_heatmap, fraction=0.046, pad=0.04)
    cbar.set_label('Pheromone Level', fontsize=9)
    
    # Highlight source and target
    ax_heatmap.axhline(y=SOURCE, color='green', linewidth=2, alpha=0.5)
    ax_heatmap.axvline(x=SOURCE, color='green', linewidth=2, alpha=0.5)
    ax_heatmap.axhline(y=TARGET, color='red', linewidth=2, alpha=0.5)
    ax_heatmap.axvline(x=TARGET, color='red', linewidth=2, alpha=0.5)
    
    plt.tight_layout()


def main():
    print("=" * 60)
    print("Enhanced ACO Traffic Routing Simulation")
    print("=" * 60)
    
    # Generate network
    net = DynamicNetwork()
    
    # Select source and target
    global SOURCE, TARGET
    if USE_RANDOM_SOURCE_TARGET:
        nodes = list(net.G.nodes())
        SOURCE = random.choice(nodes)
        nodes.remove(SOURCE)
        TARGET = random.choice(nodes)
        print(f"Randomly selected Source: {SOURCE}, Target: {TARGET}")
    
    print(f"Network: {NUM_NODES} nodes, Source: {SOURCE}, Target: {TARGET}")
    print(f"ACO: {NUM_ANTS} ants, {ITERATIONS} iterations")
    print(f"Alpha: {ALPHA}, Beta: {BETA}, Rho: {RHO}")
    print("=" * 60)
    
    net = DynamicNetwork()
    aco = AntColonyOptimizer(net)
    
    best_overall = None
    best_cost = float('inf')
    
    # Create figure with subplots
    fig = plt.figure(figsize=FIGSIZE)
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    best_overall = None
    best_cost = float('inf')
    
    # Create figure with subplots
    fig = plt.figure(figsize=FIGSIZE)
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    ax_graph = fig.add_subplot(gs[0, 0])
    ax_prob = fig.add_subplot(gs[0, 1])
    ax_stats = fig.add_subplot(gs[1, 0])
    ax_heatmap = fig.add_subplot(gs[1, 1])
    
    axes = [ax_graph, ax_prob, ax_stats, ax_heatmap]
    
    for it in range(1, ITERATIONS + 1):
        # Network dynamics step
        net.step_dynamics()
        
        # Run ACO epoch
        path, cost, stats_dict = aco.run_iteration(SOURCE, TARGET)
        
        # Get greedy path from pheromone
        gpath, gcost = aco.get_best_path_from_pheromone(SOURCE, TARGET)
        
        # Update best
        if gpath is not None and gcost < best_cost:
            best_overall = gpath
            best_cost = gcost
        
        # Store statistics
        aco.iteration_stats.append(IterationStats(
            iteration=it,
            best_cost=best_cost,
            avg_cost=stats_dict['avg_cost'],
            success_rate=stats_dict['success_rate'],
            paths_found=stats_dict['paths_found'],
            avg_path_length=stats_dict['avg_path_length'],
            pheromone_variance=stats_dict['pheromone_variance']
        ))
        
        # Visualize
        if DRAW_EVERY and (it % DRAW_EVERY == 0 or it == 1 or it == ITERATIONS):
            draw_enhanced_visualization(fig, axes, net, aco, best_overall, it, 
                                       {**stats_dict, 'best_cost': best_cost})
            plt.pause(0.1)
            
        # Console output
        if it % 10 == 0:
            print(f"[Iter {it:3d}] Best: {best_cost:.3f} | "
                  f"Current: {cost:.3f} | Success: {stats_dict['success_rate']*100:.0f}%")
    
    print("\n" + "=" * 60)
    print("=== FINAL RESULTS ===")
    print("=" * 60)
    if best_overall is None:
        print(f'No path found from {SOURCE} to {TARGET}')
    else:
        print(f'Best path: {" → ".join(map(str, best_overall))}')
        print(f'Best cost: {best_cost:.4f}')
        print(f'Path length: {len(best_overall)} nodes')
    print("=" * 60)
    
    plt.show()


if __name__ == '__main__':
    main()