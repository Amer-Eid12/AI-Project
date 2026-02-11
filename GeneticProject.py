import random
import time
import csv
import os

import matplotlib.pyplot as plt


BITS = 32


def generate_bits(n=BITS):
    return [random.randint(0, 1) for _ in range(n)]


def bits_to_str(bits):
    return "".join(str(b) for b in bits)


def fitness(chrom, target):
    score = 0
    for i in range(BITS):
        if chrom[i] == target[i]:
            score += 1
    return score


def tournament_selection(population, target, k):
    best = None
    best_fit = -1
    for _ in range(k):
        candidate = population[random.randrange(len(population))]
        f = fitness(candidate, target)
        if f > best_fit:
            best_fit = f
            best = candidate
    return best[:] 


def one_point_crossover(p1, p2, crossover_rate):
    if random.random() >= crossover_rate:
        return p1[:], p2[:]
    point = random.randint(1, BITS - 1)
    c1 = p1[:point] + p2[point:]
    c2 = p2[:point] + p1[point:]
    return c1, c2


def mutate(chrom, mutation_rate):
    for i in range(BITS):
        if random.random() < mutation_rate:
            chrom[i] = 1 - chrom[i]
    return chrom


def best_in_population(population, target):
    best = population[0]
    best_fit = fitness(best, target)
    for c in population[1:]:
        f = fitness(c, target)
        if f > best_fit:
            best_fit = f
            best = c
    return best, best_fit


def run_ga(passcode,
           pop_size=200,
           mutation_rate=0.01,
           crossover_rate=0.7,
           tournament_k=5,
           elitism=True,
           max_generations=10000):
    """
    Returns a dict with:
    - best chromosome found
    - generations taken
    - time
    - convergence history (best fitness per generation)
    """
    population = [generate_bits() for _ in range(pop_size)]
    history = []

    start = time.time()

    for gen in range(1, max_generations + 1):
        best_chrom, best_fit = best_in_population(population, passcode)
        history.append(best_fit)

        if best_fit == BITS:
            return {
                "best": best_chrom,
                "best_fitness": best_fit,
                "generations": gen,
                "time_sec": time.time() - start,
                "history": history
            }

        new_population = []

        if elitism:
            new_population.append(best_chrom[:])

        while len(new_population) < pop_size:
            p1 = tournament_selection(population, passcode, tournament_k)
            p2 = tournament_selection(population, passcode, tournament_k)

            c1, c2 = one_point_crossover(p1, p2, crossover_rate)
            c1 = mutate(c1, mutation_rate)
            c2 = mutate(c2, mutation_rate)

            new_population.append(c1)
            if len(new_population) < pop_size:
                new_population.append(c2)

        population = new_population

    best_chrom, best_fit = best_in_population(population, passcode)
    return {
        "best": best_chrom,
        "best_fitness": best_fit,
        "generations": max_generations,
        "time_sec": time.time() - start,
        "history": history
    }


def save_history_csv(history, filename):
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "best_fitness"])
        for i, val in enumerate(history, start=1):
            writer.writerow([i, val])


def plot_histories(histories, labels, title):
    plt.figure()
    for h, label in zip(histories, labels):
        plt.plot(range(1, len(h) + 1), h, label=label)
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title(title)
    plt.ylim(0, BITS)
    plt.grid(True)
    plt.legend()
    plt.show()


def main():
    passcode = generate_bits()
    print("Generated Passcode (32-bit):", bits_to_str(passcode))

    experiments = [
        {"pop_size": 100, "mutation_rate": 0.01, "crossover_rate": 0.7, "tournament_k": 5, "elitism": True},
        {"pop_size": 200, "mutation_rate": 0.01, "crossover_rate": 0.7, "tournament_k": 5, "elitism": True},
        {"pop_size": 200, "mutation_rate": 0.03, "crossover_rate": 0.7, "tournament_k": 5, "elitism": True},
        {"pop_size": 200, "mutation_rate": 0.01, "crossover_rate": 0.9, "tournament_k": 5, "elitism": True},
    ]

    out_dir = "ga_runs"
    os.makedirs(out_dir, exist_ok=True)

    all_histories = []
    labels = []

    for idx, cfg in enumerate(experiments, start=1):
        label = f"Run{idx}: pop={cfg['pop_size']}, mut={cfg['mutation_rate']}, cross={cfg['crossover_rate']}"
        print("\n---", label, "---")

        result = run_ga(
            passcode=passcode,
            pop_size=cfg["pop_size"],
            mutation_rate=cfg["mutation_rate"],
            crossover_rate=cfg["crossover_rate"],
            tournament_k=cfg["tournament_k"],
            elitism=cfg["elitism"],
            max_generations=10000
        )

        print("Best Found:", bits_to_str(result["best"]))
        print("Best Fitness:", result["best_fitness"], "/ 32")
        print("Generations:", result["generations"])
        print("Time (sec):", round(result["time_sec"], 4))

        csv_name = os.path.join(out_dir, f"convergence_run_{idx}.csv")
        save_history_csv(result["history"], csv_name)
        print("Saved convergence to:", csv_name)

        all_histories.append(result["history"])
        labels.append(label)

    plot_histories(all_histories, labels, title="GA Convergence Comparison (Best Fitness per Generation)")


if __name__ == "__main__":
    main()
