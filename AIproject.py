# Delivery Optimizer: Genetic Algorithm and Simulated Annealing based Package Routing
# ------------------------------------------------------
# This script assigns packages to delivery vehicles and optimizes routes
# using Genetic Algorithm (GA) and Simulated Annealing (SA).
# It includes route plotting and test case functionality.

import matplotlib.pyplot as plt  # For plotting vehicle routes
import math  # For distance calculation
import random  # For randomness in algorithms
import copy  # For deep copy of solutions
import time  # For timing algorithm execution
import sys  # For command-line argument parsing

# Define penalty constants
UNASSIGNED_PENALTY = 1000  # Penalty if a package is unassigned to any vehicle
PRIORITY_PENALTY = 50      # Penalty if lower-priority package is delivered before higher-priority

# Class representing a package with coordinates, weight, and priority
class Package:
    def __init__(self, x, y, weight, priority):
        self.x = x
        self.y = y
        self.weight = weight
        self.priority = priority

# Class representing a vehicle with a capacity, current load, and assigned packages
class Vehicle:    # check load,,, distribute  ,,,,, sa and ga
    def __init__(self, capacity):
        self.capacity = capacity
        self.load = 0
        self.route = []  # List of assigned Package objects

# Compute Euclidean distance between two packages (locations)
def euclidean(a, b):                                              #calculate the distance between 2 points
    return math.hypot(a.x - b.x, a.y - b.y)

# Calculate total cost of the solution (distance + penalties)
def cost(vehicles, total_packages_count):
    # Calculates the total route distance and applies penalties for:
    #  Delivering lower-priority package before higher-priority
    # Exceeding vehicle capacity
    #  Unassigned packages

    depot = Package(0, 0, 0, 0)  # Central depot at (0,0)
    total_dist = 0.0  # Total distance for all vehicles
    penalty = 0       # Total penalty

    for v in vehicles:
        load_weight = 0.0  # Track total weight in vehicle
        prev = depot

        for pkg in v.route:
            total_dist += euclidean(prev, pkg)
            load_weight += pkg.weight
            prev = pkg

        total_dist += euclidean(prev, depot)

        for i in range(len(v.route)):
            for j in range(i + 1, len(v.route)):
                if v.route[i].priority > v.route[j].priority:
                    penalty += PRIORITY_PENALTY

        if load_weight > v.capacity:
            over = load_weight - v.capacity
            penalty += over * 10

    assigned = sum(len(v.route) for v in vehicles)
    unassigned = total_packages_count - assigned
    if unassigned > 0:
        penalty += unassigned * UNASSIGNED_PENALTY

    return total_dist + penalty  # Return total cost

# Generate an initial greedy solution by assigning high priority packages first
def initialize_solution(packages, vehicles):
    # Sort packages by priority then weight
    sorted_pkgs = sorted(packages, key=lambda p: (p.priority, -p.weight))
    for pkg in sorted_pkgs:
        best = None
        for v in vehicles:
            if v.load + pkg.weight <= v.capacity:
                if best is None or v.load < best.load:
                    best = v
        if best:
            best.route.append(pkg)
            best.load += pkg.weight
    return vehicles

# Generate a neighbor solution by swapping or moving a package
def get_neighbor(vehicles):
    new_v = copy.deepcopy(vehicles)
    if len(new_v) < 2:
        return new_v

    op = random.choice([0, 1])  # 0 = swap, 1 = move

    if op == 0:
        all_pkgs = [(i, j, pkg) for i, v in enumerate(new_v) for j, pkg in enumerate(v.route)]
        if len(all_pkgs) >= 2:
            (i1, j1, p1), (i2, j2, p2) = random.sample(all_pkgs, 2)
            new_v[i1].route[j1], new_v[i2].route[j2] = p2, p1
            new_v[i1].load += p2.weight - p1.weight
            new_v[i2].load += p1.weight - p2.weight
    else:
        src, dst = random.sample(range(len(new_v)), 2)
        if new_v[src].route:
            idx = random.randrange(len(new_v[src].route))
            pkg = new_v[src].route.pop(idx)
            new_v[src].load -= pkg.weight
            if new_v[dst].load + pkg.weight <= new_v[dst].capacity:
                new_v[dst].route.append(pkg)
                new_v[dst].load += pkg.weight
            else:
                new_v[src].route.insert(idx, pkg)
                new_v[src].load += pkg.weight

    return new_v

# Simulated Annealing algorithm for optimizing package routes
def simulated_annealing(packages, vehicles, initial_temp=1000.0, cooling_rate=0.95, iterations=100):
    max_cap = max(v.capacity for v in vehicles)
    for pkg in packages:
        if pkg.weight > max_cap:
            raise ValueError(f"Package weight {pkg.weight} exceeds all vehicle capacities ({max_cap}).")

    curr = initialize_solution(packages, copy.deepcopy(vehicles))
    curr_cost = cost(curr, len(packages))
    best = copy.deepcopy(curr)
    best_cost = curr_cost

    T = initial_temp
    while T > 1:
        for _ in range(iterations):
            neigh = get_neighbor(curr)
            nc = cost(neigh, len(packages))
            delta = nc - curr_cost
            if delta < 0 or random.random() < math.exp(-delta / T):
                curr, curr_cost = neigh, nc
                if curr_cost < best_cost:
                    best, best_cost = copy.deepcopy(curr), curr_cost
        T *= cooling_rate
    return best

# Convert a chromosome to a valid solution

def solution_from_chromosome(chrom, packages, vehicles):           # take the initial value and start distribute to trucks
    new_v = [Vehicle(v.capacity) for v in vehicles]
    for i, vid in enumerate(chrom):
        pkg = packages[i]
        if new_v[vid].load + pkg.weight <= new_v[vid].capacity:
            new_v[vid].route.append(pkg)
            new_v[vid].load += pkg.weight
        else:
            assigned = False
            for v in new_v:
                if v.load + pkg.weight <= v.capacity:
                    v.route.append(pkg)
                    v.load += pkg.weight
                    assigned = True
                    break
            if not assigned:
                new_v[vid].route.append(pkg)
                new_v[vid].load += pkg.weight
    return new_v

# Create a valid chromosome by randomly assigning packages to vehicles

def generate_random_chromosome(packages, vehicles):                      #gives the initial state for GA
    while True:
        chrom = [random.randrange(len(vehicles)) for _ in packages]
        sol = solution_from_chromosome(chrom, packages, vehicles)
        if all(v.load <= v.capacity for v in sol):
            return chrom

# Select best chromosome from a random sample.
#in GA for parents
def tournament_selection(population, packages, vehicles, k=3):
    contestants = random.sample(population, k)
    best = min(contestants, key=lambda ch: cost(solution_from_chromosome(ch, packages, vehicles), len(packages)))
    return best

# Perform one-point crossover between two chromosomes
#to generate childrens in GA
def crossover(ch1, ch2):
    if len(ch1) < 2:
        return copy.deepcopy(ch1), copy.deepcopy(ch2)
    pt = random.randint(1, len(ch1) - 1)
    return ch1[:pt] + ch2[pt:], ch2[:pt] + ch1[pt:]


# Randomly mutate one gene in a chromosome

def mutate(chrom, vehicles):
    idx = random.randrange(len(chrom))
    chrom[idx] = random.randrange(len(vehicles))

# Genetic Algorithm for optimizing delivery routes
def genetic_algorithm(packages, vehicles, population_size=50, mutation_rate=0.01, generations=100):
    max_cap = max(v.capacity for v in vehicles)
    for pkg in packages:
        if pkg.weight > max_cap:
            raise ValueError(f"Package weight {pkg.weight} exceeds all vehicle capacities ({max_cap}).")

    population = [generate_random_chromosome(packages, vehicles) for _ in range(population_size)]
    for _ in range(generations):
        new_pop = []
        while len(new_pop) < population_size:
            p1 = tournament_selection(population, packages, vehicles)
            p2 = tournament_selection(population, packages, vehicles)
            c1, c2 = crossover(p1, p2)
            if random.random() < mutation_rate:
                mutate(c1, vehicles)
            if random.random() < mutation_rate:
                mutate(c2, vehicles)
            new_pop.extend([c1, c2])
        population = new_pop[:population_size]

    best_chrom = min(population, key=lambda ch: cost(solution_from_chromosome(ch, packages, vehicles), len(packages)))
    return solution_from_chromosome(best_chrom, packages, vehicles)

# Ask user to enter vehicles and load packages from CSV file
def read_input():
    n = int(input("Enter number of vehicles: "))
    vehicles = []
    for i in range(n):
        cap = float(input(f"  Capacity of vehicle {i+1}: "))
        vehicles.append(Vehicle(cap))

    path = input("Enter path to package file (CSV with x,y,weight,priority): ")
    packages = []
    with open(path) as f:
        for line in f:
            x, y, w, p = map(float, line.split(','))
            packages.append(Package(x, y, w, int(p)))
    return packages, vehicles

# Compare performance of GA and SA algorithms
def evaluate_algorithms(packages, vehicles, runs=10):
    ga_costs, sa_costs = [], []
    ga_times, sa_times = [], []

    for _ in range(runs):
        t0 = time.perf_counter()
        ga_sol = genetic_algorithm(packages, vehicles, population_size=100, mutation_rate=0.02, generations=200)
        t1 = time.perf_counter()
        ga_costs.append(cost(ga_sol, len(packages)))
        ga_times.append(t1 - t0)

        t0 = time.perf_counter()
        sa_sol = simulated_annealing(packages, vehicles, initial_temp=1000, cooling_rate=0.95, iterations=100)
        t1 = time.perf_counter()
        sa_costs.append(cost(sa_sol, len(packages)))
        sa_times.append(t1 - t0)

    def stats(lst):
        return min(lst), sum(lst) / len(lst), max(lst)

    print(f"GA cost  → best={stats(ga_costs)[0]:.2f}, avg={stats(ga_costs)[1]:.2f}, worst={stats(ga_costs)[2]:.2f}")
    print(f"SA cost  → best={stats(sa_costs)[0]:.2f}, avg={stats(sa_costs)[1]:.2f}, worst={stats(sa_costs)[2]:.2f}")
    print(f"GA time  → avg {sum(ga_times)/len(ga_times):.3f}s")
    print(f"SA time  → avg {sum(sa_times)/len(sa_times):.3f}s")

# Plot the final solution (routes)
def plot_solution(solution, title):
    depot = (0, 0)
    plt.figure()
    for vid, v in enumerate(solution):
        xs = [depot[0]] + [p.x for p in v.route] + [depot[0]]
        ys = [depot[1]] + [p.y for p in v.route] + [depot[1]]
        plt.plot(xs, ys, marker='o', label=f'Vehicle {vid+1}')
    plt.title(title)
    plt.xlabel('X coordinate')
    plt.ylabel('Y coordinate')
    plt.legend()
    plt.grid(True)
    plt.show()

# Main function to execute optimization algorithms
def main():
    packages, vehicles = read_input()
    try:
        ga_solution = genetic_algorithm(packages, vehicles, population_size=100, mutation_rate=0.02, generations=200)
    except ValueError as e:
        print(f"Error running GA: {e}")
        return
    print(f"GA best cost: {cost(ga_solution, len(packages))}")
    for vid, v in enumerate(ga_solution):
        print(f"  Vehicle {vid+1} (load={v.load}):", [(p.x, p.y, p.priority) for p in v.route])
    plot_solution(ga_solution, "GA Route")

    try:
        sa_solution = simulated_annealing(packages, vehicles)
    except ValueError as e:
        print(f"Error running SA: {e}")
        return
    print(f"SA best cost: {cost(sa_solution, len(packages))}")
    for vid, v in enumerate(sa_solution):
        print(f"  Vehicle {vid+1} (load={v.load}):", [(p.x, p.y, p.priority) for p in v.route])
    plot_solution(sa_solution, "SA Route")

# Run built-in example test case with known priorities
def run_test_cases():
    print("=== Running Priority Test Case ===")
    vehicles = [Vehicle(capacity=100)]
    packages = [
        Package(10,  0, weight=50, priority=1),
        Package( 0, 10, weight=50, priority=2),
        Package(-10,0, weight=50, priority=3),
    ]
    ga_sol = genetic_algorithm(packages, vehicles, population_size=50, mutation_rate=0.01, generations=100)
    print("-- GA solution --")
    for vid, v in enumerate(ga_sol, 1):
        print(f" Vehicle {vid} load={v.load}:", [(p.x, p.y, p.priority) for p in v.route])
    print("GA cost:", cost(ga_sol, len(packages)))

    sa_sol = simulated_annealing(packages, vehicles, initial_temp=1000, cooling_rate=0.95, iterations=100)
    print("-- SA solution --")
    for vid, v in enumerate(sa_sol, 1):
        print(f" Vehicle {vid} load={v.load}:", [(p.x, p.y, p.priority) for p in v.route])
    print("SA cost:", cost(sa_sol, len(packages)))
    print("==============================\n")

# Run the main logic or test mode
if __name__ == '__main__':
    if '--test' in sys.argv:
        run_test_cases()
        sys.exit(0)
    else:
        main()
