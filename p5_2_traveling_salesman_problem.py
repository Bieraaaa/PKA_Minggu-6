import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
import random

np.set_printoptions(precision=2)
pd.set_option('display.precision', 2)

# make the results repeatable
np.random.seed(1234)

# -----------------------------
# Helper Functions
# -----------------------------
def get_neighbors(tour):
    """Generate neighbors by swapping two cities."""
    neighbors = []
    for i in range(len(tour)):
        for j in range(i+1, len(tour)):
            new_tour = tour[:]
            new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
            neighbors.append(new_tour)
    return neighbors

def steepest_hill_climb(tsp, max_iter=500):
    """Steepest-ascent hill climbing"""
    current_tour = random_tour(len(tsp["pos"]))
    current_len = tour_length(tsp, current_tour)

    for _ in range(max_iter):
        neighbors = get_neighbors(current_tour)
        best_neighbor = min(neighbors, key=lambda t: tour_length(tsp, t))
        best_len = tour_length(tsp, best_neighbor)

        if best_len < current_len:
            current_tour, current_len = best_neighbor, best_len
        else:
            break
    return current_tour, current_len

def steepest_with_restarts(tsp, restarts=20):
    """Steepest-ascent hill climbing with random restarts"""
    best_tour, best_len = None, float("inf")

    for _ in range(restarts):
        tour, length = steepest_hill_climb(tsp)
        if length < best_len:
            best_tour, best_len = tour, length
    return best_tour, best_len

def random_tour(n):
    """Create a random tour"""

    tour = list(range(n))
    random.shuffle(tour)
    return(tour)

random_tour(10)

from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform

def random_tsp(n):
    """
    Create a random (Euclidean) traveling salesman problem. Choose n points randomly in a 1 x 1 unit square and calulates a
    pairwise Euclidean distance matrix.
    """

    pos = pd.DataFrame({
        "x" : np.random.uniform(size = n),
        "y" : np.random.uniform(size = n)
    })

    dist = squareform(pdist(pos))

    return({"pos": pos, "dist": dist})

tsp = random_tsp(10)

print(f"Positions:\n{tsp['pos']}")
print(f"Distance matrix:\n{pd.DataFrame(tsp['dist'])})")

def tour_length(tsp, tour):
    """Caclulate the length of a tour, i.e., the objective function."""

    # make sure tour is a Python list (not an array or a numpy.array)
    if not isinstance(tour, list): tour = tour.tolist()

    tl = 0
    dist = tsp["dist"]

    for i in range(len(tour)-1):
        tl += dist[tour[i], tour[i+1]]

    tl += dist[tour[-1], tour[0]]

    return(tl)

tour = random_tour(10)
tour_length(tsp, tour)

def show_tsp(tsp, tour = None):
    """display the traveling salesman problem and a tour."""

    pos = tsp["pos"]

    plt.scatter(pos["x"], pos["y"])

    if tour is not None:
        # make sure tour is a Python list (not an array or a numpy.array)
        if not isinstance(tour, list): tour = tour.tolist()

        print(f"Tour length: {round(tour_length(tsp, tour), 2)}")

        pos_ = pos.reindex(tour)
        pos_ =  pos_.iloc[list(range(len(pos_))) + [0]]
        plt.plot(pos_["x"], pos_["y"])

    plt.show()

best_tour, best_len = steepest_with_restarts(tsp, restarts=20)
show_tsp(tsp, best_tour)

d = tsp["dist"]

# -----------------------------
# Hill Climbing Variants Soal 1
# -----------------------------

def steepest_hill_climb(tsp, max_iter=500):
    """Steepest-ascent hill climbing."""
    current_tour = random_tour(len(tsp["pos"]))
    current_len = tour_length(tsp, current_tour)
    for _ in range(max_iter):
        neighbors = get_neighbors(current_tour)
        best_neighbor = min(neighbors, key=lambda t: tour_length(tsp, t))
        best_len = tour_length(tsp, best_neighbor)
        if best_len < current_len:
            current_tour, current_len = best_neighbor, best_len
        else:
            break
    return current_tour, current_len

def steepest_with_restarts(tsp, restarts=20):
    """Steepest-ascent hill climbing with random restarts."""
    best_tour, best_len = None, float("inf")
    for _ in range(restarts):
        tour, length = steepest_hill_climb(tsp)
        if length < best_len:
            best_tour, best_len = tour, length
    return best_tour, best_len

def stochastic_hill_climb(tsp, max_iter=500):
    """Stochastic Hill Climbing: pick random improving neighbor."""
    current_tour = random_tour(len(tsp["pos"]))
    current_len = tour_length(tsp, current_tour)
    for _ in range(max_iter):
        neighbors = get_neighbors(current_tour)
        improving = [n for n in neighbors if tour_length(tsp, n) < current_len]
        if not improving:
            break
        chosen = random.choice(improving)
        current_tour, current_len = chosen, tour_length(tsp, chosen)
    return current_tour, current_len

def first_choice_hill_climb(tsp, max_iter=500):
    """First-choice Hill Climbing: accept first better neighbor found."""
    current_tour = random_tour(len(tsp["pos"]))
    current_len = tour_length(tsp, current_tour)
    for _ in range(max_iter):
        i, j = random.sample(range(len(current_tour)), 2)
        new_tour = current_tour[:]
        new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
        new_len = tour_length(tsp, new_tour)
        if new_len < current_len:
            current_tour, current_len = new_tour, new_len
    return current_tour, current_len

def simulated_annealing(tsp, max_iter=2000, start_temp=100.0, alpha=0.995):
    """Simulated Annealing."""
    current_tour = random_tour(len(tsp["pos"]))
    current_len = tour_length(tsp, current_tour)
    best_tour, best_len = current_tour, current_len
    temp = start_temp
    for _ in range(max_iter):
        i, j = random.sample(range(len(current_tour)), 2)
        new_tour = current_tour[:]
        new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
        new_len = tour_length(tsp, new_tour)
        delta = new_len - current_len
        if delta < 0 or random.random() < math.exp(-delta/temp):
            current_tour, current_len = new_tour, new_len
            if current_len < best_len:
                best_tour, best_len = current_tour, current_len
        temp *= alpha
    return best_tour, best_len

# -----------------------------
# Contoh Eksekusi
# -----------------------------
tsp = random_tsp(10)

# Steepest with restarts
best_tour, best_len = steepest_with_restarts(tsp, restarts=20)
show_tsp(tsp, best_tour)

# Stochastic Hill Climbing
tour_s, len_s = stochastic_hill_climb(tsp)
show_tsp(tsp, tour_s)

# First-choice Hill Climbing
tour_fc, len_fc = first_choice_hill_climb(tsp)
show_tsp(tsp, tour_fc)

# Simulated Annealing
tour_sa, len_sa = simulated_annealing(tsp)
show_tsp(tsp, tour_sa)

# -----------------------------
# Steepest-ascend Hill Climbing Search with Random Restarts : soal 2
# -----------------------------

tsp = random_tsp(10)  # buat TSP baru dengan 10 kota

best_tour_restart, best_len_restart = steepest_with_restarts(tsp, restarts=20)

print("=== Steepest-Ascent Hill Climbing with Random Restarts ===")
print(f"Best Tour: {best_tour_restart}")
print(f"Best Length: {best_len_restart:.2f}")

# visualisasi hasil
show_tsp(tsp, best_tour_restart)

# -----------------------------
# Chooses randomly from among all uphill moves : soal 3
# -----------------------------

tsp = random_tsp(10)  # buat TSP baru dengan 10 kota

tour_stoch, len_stoch = stochastic_hill_climb(tsp)

print("=== Stochastic Hill Climbing ===")
print(f"Best Tour: {tour_stoch}")
print(f"Best Length: {len_stoch:.2f}")

# visualisasi hasil
show_tsp(tsp, tour_stoch)

# -----------------------------
# Generate one random neighbor at a time and accept it if better : soal 4
# -----------------------------

tsp = random_tsp(10)  # buat problem TSP baru

tour_fc, len_fc = first_choice_hill_climb(tsp)

print("=== First-choice Hill Climbing ===")
print(f"Best Tour: {tour_fc}")
print(f"Best Length: {len_fc:.2f}")

# Visualisasi hasil
show_tsp(tsp, tour_fc)

# -----------------------------
# Simulated Annealing : soal 5
# -----------------------------

tsp = random_tsp(10)  # buat problem TSP baru

tour_sa, len_sa = simulated_annealing(tsp, max_iter=2000, start_temp=100.0, alpha=0.995)

print("=== Simulated Annealing ===")
print(f"Best Tour: {tour_sa}")
print(f"Best Length: {len_sa:.2f}")

# Visualisasi hasil
show_tsp(tsp, tour_sa)

# -----------------------------
# Compare Performance : soal 6
# -----------------------------
import time

def compare_algorithms(sizes=[10, 20, 30], restarts=20):
    results = []
    for n in sizes:
        print(f"\n=== Running for {n} cities ===")
        tsp = random_tsp(n)

        # Steepest Hill Climb
        t0 = time.time()
        tour_shc, len_shc = steepest_hill_climb(tsp)
        t1 = time.time()
        results.append(("Steepest Hill Climb", n, len_shc, (t1 - t0) * 1e3))

        # Steepest with Restarts
        t0 = time.time()
        tour_swr, len_swr = steepest_with_restarts(tsp, restarts=restarts)
        t1 = time.time()
        results.append(("Steepest w/ Restarts", n, len_swr, (t1 - t0) * 1e3))

        # Stochastic Hill Climb
        t0 = time.time()
        tour_stoc, len_stoc = stochastic_hill_climb(tsp)
        t1 = time.time()
        results.append(("Stochastic Hill Climb", n, len_stoc, (t1 - t0) * 1e3))

        # First-choice Hill Climb
        t0 = time.time()
        tour_fc, len_fc = first_choice_hill_climb(tsp)
        t1 = time.time()
        results.append(("First-choice Hill Climb", n, len_fc, (t1 - t0) * 1e3))

        # Simulated Annealing
        t0 = time.time()
        tour_sa, len_sa = simulated_annealing(tsp, max_iter=2000)
        t1 = time.time()
        results.append(("Simulated Annealing", n, len_sa, (t1 - t0) * 1e3))

    # Simpan hasil ke dataframe untuk tabel rapi
    df = pd.DataFrame(results, columns=["Algorithm", "Cities", "Best Length", "Runtime (ms)"])
    return df

# -----------------------------
# Eksekusi perbandingan
# -----------------------------
df_results = compare_algorithms(sizes=[10, 20, 30])
print(df_results)

# -----------------------------
# Genetic Algorithm : soal bonus
# -----------------------------
def crossover(parent1, parent2):
    """Ordered Crossover (OX) untuk TSP"""
    n = len(parent1)
    a, b = sorted(random.sample(range(n), 2))
    child = [None] * n
    # ambil bagian dari parent1
    child[a:b] = parent1[a:b]
    # isi sisa dengan parent2 urut
    fill = [city for city in parent2 if city not in child]
    idx = 0
    for i in range(n):
        if child[i] is None:
            child[i] = fill[idx]
            idx += 1
    return child

def mutate(tour, mutation_rate=0.1):
    """Mutasi dengan swap dua kota"""
    new_tour = tour[:]
    if random.random() < mutation_rate:
        i, j = random.sample(range(len(tour)), 2)
        new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
    return new_tour

def genetic_algorithm(tsp, pop_size=50, generations=200, mutation_rate=0.1):
    n = len(tsp["pos"])
    # Inisialisasi populasi random
    population = [random_tour(n) for _ in range(pop_size)]

    best_tour = None
    best_len = float("inf")

    for _ in range(generations):
        # Evaluasi populasi
        fitness = [(tour, tour_length(tsp, tour)) for tour in population]
        fitness.sort(key=lambda x: x[1])  # sort by tour length

        # Simpan best solution
        if fitness[0][1] < best_len:
            best_tour, best_len = fitness[0]

        # Selection (elitism + roulette style)
        new_population = [fitness[0][0]]  # elitism
        probs = [1 / (f[1] + 1e-6) for f in fitness]  # invers distance
        total_prob = sum(probs)

        while len(new_population) < pop_size:
            parent1 = random.choices([f[0] for f in fitness], weights=probs, k=1)[0]
            parent2 = random.choices([f[0] for f in fitness], weights=probs, k=1)[0]
            child = crossover(parent1, parent2)
            child = mutate(child, mutation_rate)
            new_population.append(child)

        population = new_population

    return best_tour, best_len

# -----------------------------
# Eksekusi Genetic Algorithm
# -----------------------------
tsp = random_tsp(15)  # contoh untuk 15 kota
best_tour, best_len = genetic_algorithm(tsp, pop_size=50, generations=300, mutation_rate=0.2)
show_tsp(tsp, best_tour)
print(f"Best length (GA): {best_len:.2f}")