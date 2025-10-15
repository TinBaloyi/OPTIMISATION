import random
import math
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# PARAMETERS
NUM_NODES = 24
AVG_DEGREE = 3
SEED = None  

# Problem (will randomize source/target each run)
SOURCE = None
TARGET = None

# ACO parameters
NUM_ANTS = 100
ALPHA = 1.0
BETA = 3.0
RHO = 0.12
Q = 1.0
INITIAL_PHER = 1.0
ANT_STEPS_LIMIT = 200
ITERATIONS = 200

# Dynamics
EDGE_CONGESTION_PROB = 0.14
CONGESTION_MAG = 3.5
CONGESTION_DURATION = (3, 12)

# Visualization
FIGSIZE = (16, 8)
DRAW_EVERY = 1
PAUSE_TIME = 0.05


# FITNESS FUNCTION (Objective): minimize total route cost
def fitness_function(cost):
    #Fitness = inverse of cost since ACO minimizes cost
    if cost == float("inf") or cost <= 0:
        return 0
    return 1.0 / cost  # higher fitness = better solution



# UTILITIES
def edge_key(u, v):
    return (min(u, v), max(u, v))


class EdgeState:
    def __init__(self, base_cost: float):
        self.base_cost = float(base_cost)
        self.congested = False
        self.remaining = 0

    def current_cost(self):
        return self.base_cost * (CONGESTION_MAG if self.congested else 1.0)


class DynamicNetwork:
    def __init__(self, n_nodes=NUM_NODES, avg_degree=AVG_DEGREE, G: nx.Graph = None):
        if G is None:
            self.G = self._generate_random_graph(n_nodes, avg_degree)
        else:
            self.G = G.copy()
        self.edge_state = {}
        for u, v, data in self.G.edges(data=True):
            w = float(data.get("weight", random.uniform(1.0, 10.0)))
            self.edge_state[edge_key(u, v)] = EdgeState(w)
            self.G[u][v]["base_weight"] = w

    def _generate_random_graph(self, n, avg_degree):
        p = min(0.95, max(0.05, avg_degree / max(1, n - 1)))
        G = nx.erdos_renyi_graph(n, p, seed=SEED)
        # ensure connectivity
        if not nx.is_connected(G):
            components = list(nx.connected_components(G))
            for i in range(1, len(components)):
                a = random.choice(list(components[0]))
                b = random.choice(list(components[i]))
                G.add_edge(a, b)
        for u, v in G.edges():
            G[u][v]["weight"] = random.uniform(1.0, 10.0)
        return G

    def neighbors(self, n):
        return list(self.G.neighbors(n))

    def current_cost(self, u, v):
        return self.edge_state[edge_key(u, v)].current_cost()

    def step_dynamics(self):
        for st in self.edge_state.values():
            if st.congested:
                st.remaining -= 1
                if st.remaining <= 0:
                    st.congested = False
                    st.remaining = 0
            else:
                if random.random() < EDGE_CONGESTION_PROB:
                    st.congested = True
                    st.remaining = random.randint(*CONGESTION_DURATION)

    def get_edge_costs(self):
        return {e: st.current_cost() for e, st in self.edge_state.items()}



# ACO Core
class AntColonyOptimizer:
    def __init__(self, net: DynamicNetwork):
        self.net = net
        self.pheromone = {e: INITIAL_PHER for e in self.net.edge_state.keys()}

    def heuristic(self, u, v):
        return 1.0 / (self.net.current_cost(u, v) + 1e-9)

    def _choose_next(self, current, visited):
        nbrs = [n for n in self.net.neighbors(current) if n not in visited]
        if not nbrs:
            return None
        weights = []
        for n in nbrs:
            e = edge_key(current, n)
            tau = (self.pheromone[e] ** ALPHA)
            eta = (self.heuristic(current, n) ** BETA)
            weights.append(tau * eta)
        s = sum(weights)
        if s <= 0:
            return random.choice(nbrs)
        probs = [w / s for w in weights]
        return random.choices(nbrs, weights=probs, k=1)[0]

    def path_cost(self, path):
        return sum(self.net.current_cost(path[i], path[i + 1]) for i in range(len(path) - 1))

    def run_epoch(self, source, target):
        all_paths = []
        all_costs = []
        all_lengths = []
        for _ in range(NUM_ANTS):
            path = [source]
            visited = {source}
            steps = 0
            while path[-1] != target and steps < ANT_STEPS_LIMIT:
                nxt = self._choose_next(path[-1], visited)
                if nxt is None:
                    break
                path.append(nxt)
                visited.add(nxt)
                steps += 1
            if path[-1] == target:
                c = self.path_cost(path)
                all_paths.append(path)
                all_costs.append(c)
                all_lengths.append(len(path))
        # evaporate
        for e in list(self.pheromone.keys()):
            self.pheromone[e] *= (1.0 - RHO)
        # deposit
        for path, cost in zip(all_paths, all_costs):
            deposit = Q / (cost + 1e-9)
            for i in range(len(path) - 1):
                e = edge_key(path[i], path[i + 1])
                self.pheromone[e] += deposit
        # stats
        stats = {
            "paths_found": len(all_paths),
            "success_rate": (len(all_paths) / NUM_ANTS) if NUM_ANTS > 0 else 0,
            "best_cost": (min(all_costs) if all_costs else float("inf")),
            "avg_cost": (sum(all_costs) / len(all_costs) if all_costs else float("inf")),
            "avg_path_length": (sum(all_lengths) / len(all_lengths) if all_lengths else 0),
        }
        return all_paths, stats

    def greedy_from_pheromone(self, source, target):
        current = source
        path = [current]
        visited = {current}
        for _ in range(len(self.net.G.nodes()) * 2):
            nbrs = [n for n in self.net.neighbors(current) if n not in visited]
            if not nbrs:
                break
            scores = []
            for n in nbrs:
                e = edge_key(current, n)
                scores.append(
                    (self.pheromone[e] ** ALPHA) * (self.heuristic(current, n) ** BETA)
                )
            idx = int(np.argmax(scores))
            current = nbrs[idx]
            path.append(current)
            visited.add(current)
            if current == target:
                break
        if path[-1] != target:
            return None, float("inf")
        return path, self.path_cost(path)



# RUN & VISUALIZATION

def build_new_run():
    if SEED is not None:
        random.seed(SEED)
        np.random.seed(SEED)
    else:
        random.seed()
        np.random.seed(None)
    net = DynamicNetwork()
    s, t = random.sample(list(net.G.nodes()), 2)
    global SOURCE, TARGET
    SOURCE, TARGET = s, t
    aco = AntColonyOptimizer(net)
    pos = nx.spring_layout(net.G, seed=random.randint(0, 10000))
    return net, aco, pos


def draw_iteration(net, aco, pos, best_global, best_cost_global, best_history, iteration, stats_dict, ax_net, ax_stats, ax_plot):
    ax_net.clear()
    ax_stats.clear()
    ax_plot.clear()
    G = net.G

    # Draw network nodes and edges
    nx.draw_networkx_nodes(G, pos, node_size=220, node_color="lightblue", ax=ax_net)
    nx.draw_networkx_labels(G, pos, font_size=8, ax=ax_net)
    pher_vals = np.array(list(aco.pheromone.values()))
    ph_max = pher_vals.max() if pher_vals.size > 0 else 1.0

    normal_edges, congested_edges, widths_normal = [], [], []
    for u, v in G.edges():
        k = edge_key(u, v)
        w = 0.5 + 4.0 * (aco.pheromone.get(k, INITIAL_PHER) / ph_max)
        if net.edge_state[k].congested:
            congested_edges.append((u, v))
        else:
            normal_edges.append((u, v))
            widths_normal.append(w)

    nx.draw_networkx_edges(G, pos, edgelist=normal_edges, ax=ax_net, edge_color="#888", width=widths_normal)
    nx.draw_networkx_edges(G, pos, edgelist=congested_edges, ax=ax_net, edge_color="red", style="dashed", width=2.5)

    if best_global:
        path_edges = [(best_global[i], best_global[i + 1]) for i in range(len(best_global) - 1)]
        nx.draw_networkx_edges(G, pos, edgelist=path_edges, ax=ax_net, edge_color="blue", width=3.5)

    ax_net.scatter([pos[SOURCE][0]], [pos[SOURCE][1]], s=300, c="green", marker="o", label="SOURCE")
    ax_net.scatter([pos[TARGET][0]], [pos[TARGET][1]], s=300, c="orange", marker="X", label="TARGET")
    ax_net.set_title("Dynamic Network (Red = Congested, Blue = Best Path)")
    ax_net.axis("off")

    # Compute fitness and moving average
    best_fitness = fitness_function(best_cost_global)
    fitness_history = [fitness_function(c) for c in best_history]

    # Moving average smoothing for better visualization
    def moving_average(values, window=5):
        if len(values) < window:
            return values
        return np.convolve(values, np.ones(window) / window, mode="valid")

    smooth_cost = moving_average(best_history, window=8)
    smooth_fitness = moving_average(fitness_history, window=8)
    x_vals = np.arange(1, len(smooth_cost) + 1)

    # Stats text
    stats_text = f"""
=== Iteration Statistics ===
Iteration: {iteration}/{ITERATIONS}
Objective: Minimize Path Cost
Paths Found: {stats_dict['paths_found']}/{NUM_ANTS}
Success Rate: {stats_dict['success_rate']*100:.1f}%
Best Cost: {stats_dict['best_cost']:.3f}
Avg Cost: {stats_dict['avg_cost']:.3f}
Best Fitness: {best_fitness:.5f}
Pheromone Var: {np.var(list(aco.pheromone.values())):.3f}
Congested Edges: {sum(1 for st in net.edge_state.values() if st.congested)}
"""
    ax_stats.text(
        0.02,
        0.98,
        stats_text,
        transform=ax_stats.transAxes,
        fontsize=10,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.6),
    )
    ax_stats.axis("off")

    # Plot optimization trend
    ax_plot.plot(best_history, color="#e74c3c", alpha=0.3, label="Raw Best Cost")
    ax_plot.plot(x_vals, smooth_cost, color="red", linewidth=2.5, label="Smoothed Cost ↓ (Minimize)")

    ax_plot.plot(fitness_history, color="#3498db", alpha=0.3, label="Raw Fitness")
    ax_plot.plot(x_vals, smooth_fitness, color="blue", linewidth=2.5, label="Smoothed Fitness ↑ (Maximize)")

    ax_plot.set_xlabel("Iteration")
    ax_plot.set_ylabel("Value")
    ax_plot.set_title("Optimization Trend — Cost ↓ vs Fitness ↑")
    ax_plot.legend(loc="best")
    ax_plot.grid(True, linestyle="--", alpha=0.4)

    legend_patches = [
        Patch(facecolor="#888", edgecolor="k", label="Normal edge"),
        Patch(facecolor="red", label="Congested edge"),
        Patch(facecolor="blue", label="Best path"),
        Patch(facecolor="green", label="Source"),
        Patch(facecolor="orange", label="Target"),
    ]
    ax_net.legend(handles=legend_patches, loc="upper right")

def main():
    net, aco, pos = build_new_run()
    best_global = None
    best_cost_global = float("inf")
    best_history = []

    fig = plt.figure(figsize=FIGSIZE)
    gs = fig.add_gridspec(2, 2, width_ratios=[2, 1])
    ax_net = fig.add_subplot(gs[:, 0])
    ax_stats = fig.add_subplot(gs[0, 1])
    ax_plot = fig.add_subplot(gs[1, 1])
    plt.ion()

    for it in range(1, ITERATIONS + 1):
        net.step_dynamics()
        paths, stats = aco.run_epoch(SOURCE, TARGET)
        gpath, gcost = aco.greedy_from_pheromone(SOURCE, TARGET)
        if gpath is not None and gcost < best_cost_global:
            best_global = gpath
            best_cost_global = gcost
        best_history.append(best_cost_global if best_global else float("inf"))
        if it % DRAW_EVERY == 0:
            draw_iteration(net, aco, pos, best_global, best_cost_global, best_history, it, stats, ax_net, ax_stats, ax_plot)
            plt.pause(PAUSE_TIME)

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
