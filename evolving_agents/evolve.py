"""Evolving agents: creatures learn to find food by mutation and selection.

No gradient descent and no training data. Each creature has a tiny brain
(a fixed-shape network) whose weights are its genome. Creatures that eat more
food in a simulated life are more likely to pass their genome on, with
crossover and random mutation. Standard library only.
"""
import math
import random
from dataclasses import dataclass

WORLD = 100.0          # square world; edges wrap around
N_FOOD = 12
STEPS = 200            # length of one life
MAX_SPEED = 2.0
MAX_TURN = 0.4         # radians per step
EAT_RADIUS = 2.5
N_IN, N_HID, N_OUT = 3, 6, 2
GENOME_LEN = (N_IN + 1) * N_HID + (N_HID + 1) * N_OUT


def wrap_delta(a, b):
    """Shortest signed distance from a to b on the wrapping axis."""
    d = (b - a) % WORLD
    return d - WORLD if d > WORLD / 2 else d


def think(genome, inputs):
    """Run the brain: inputs -> hidden (tanh) -> (turn, speed) in [-1, 1]."""
    ins = list(inputs) + [1.0]
    k = 0
    hidden = []
    for _ in range(N_HID):
        s = 0.0
        for x in ins:
            s += genome[k] * x
            k += 1
        hidden.append(math.tanh(s))
    hidden.append(1.0)
    out = []
    for _ in range(N_OUT):
        s = 0.0
        for h in hidden:
            s += genome[k] * h
            k += 1
        out.append(math.tanh(s))
    return out


def new_food(rng):
    return [[rng.uniform(0, WORLD), rng.uniform(0, WORLD)] for _ in range(N_FOOD)]


def live(genome, seed, steps=STEPS):
    """Simulate one life; fitness is the amount of food eaten."""
    rng = random.Random(seed)
    food = new_food(rng)
    x, y = rng.uniform(0, WORLD), rng.uniform(0, WORLD)
    heading = rng.uniform(0, 2 * math.pi)
    eaten = 0
    for _ in range(steps):
        # sense: nearest food, relative to heading
        best, bd = None, 1e9
        for f in food:
            dx, dy = wrap_delta(x, f[0]), wrap_delta(y, f[1])
            d = math.hypot(dx, dy)
            if d < bd:
                best, bd = (dx, dy), d
        angle = math.atan2(best[1], best[0]) - heading
        sensors = (math.sin(angle), math.cos(angle), min(bd / (WORLD / 2), 1.0))
        turn, speed = think(genome, sensors)
        heading += turn * MAX_TURN
        v = (speed + 1) / 2 * MAX_SPEED
        x = (x + math.cos(heading) * v) % WORLD
        y = (y + math.sin(heading) * v) % WORLD
        # eat
        for f in food:
            if math.hypot(wrap_delta(x, f[0]), wrap_delta(y, f[1])) < EAT_RADIUS:
                eaten += 1
                f[0], f[1] = rng.uniform(0, WORLD), rng.uniform(0, WORLD)
    return eaten


def fitness(genome, seeds):
    return sum(live(genome, s) for s in seeds) / len(seeds)


def random_genome(rng):
    return [rng.gauss(0, 1) for _ in range(GENOME_LEN)]


def crossover(a, b, rng):
    return [x if rng.random() < 0.5 else y for x, y in zip(a, b)]


def mutate(g, rng, rate=0.1, sigma=0.3):
    return [w + rng.gauss(0, sigma) if rng.random() < rate else w for w in g]


def tournament(scored, rng, k=3):
    return max(rng.sample(scored, k), key=lambda p: p[0])[1]


@dataclass
class Result:
    best_genome: list
    history: list  # per generation: (best, mean) fitness


def evolve(pop_size=60, generations=40, episodes=3, elite=2, seed=0, log=None):
    rng = random.Random(seed)
    pop = [random_genome(rng) for _ in range(pop_size)]
    history = []
    best_genome = pop[0]
    for gen in range(generations):
        # same environments for everyone in a generation, new ones each generation
        seeds = [rng.randrange(10**9) for _ in range(episodes)]
        scored = sorted(((fitness(g, seeds), g) for g in pop), key=lambda p: -p[0])
        best, mean = scored[0][0], sum(s for s, _ in scored) / len(scored)
        history.append((best, mean))
        best_genome = scored[0][1]
        if log:
            log(gen, best, mean)
        nxt = [g for _, g in scored[:elite]]
        while len(nxt) < pop_size:
            child = crossover(tournament(scored, rng), tournament(scored, rng), rng)
            nxt.append(mutate(child, rng))
        pop = nxt
    return Result(best_genome, history)


def save_svg(history, path, w=640, h=320, pad=40):
    """Write a dependency-free line chart of best and mean fitness."""
    top = max(b for b, _ in history) or 1
    n = max(len(history) - 1, 1)

    def pts(i):
        return " ".join(
            f"{pad + t * (w - 2 * pad) / n:.1f},{h - pad - v[i] * (h - 2 * pad) / top:.1f}"
            for t, v in enumerate(history)
        )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'font-family="sans-serif" font-size="12">'
        f'<rect width="100%" height="100%" fill="white"/>'
        f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#888"/>'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#888"/>'
        f'<polyline fill="none" stroke="#1f77b4" stroke-width="2" points="{pts(0)}"/>'
        f'<polyline fill="none" stroke="#ff7f0e" stroke-width="2" points="{pts(1)}"/>'
        f'<text x="{pad}" y="20">Food eaten per life (blue: best, orange: mean)</text>'
        f'<text x="{pad-5}" y="{pad+4}" text-anchor="end">{top:.0f}</text>'
        f'<text x="{w-pad}" y="{h-pad+16}" text-anchor="end">generation {len(history)}</text>'
        f"</svg>"
    )
    with open(path, "w") as f:
        f.write(svg)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Evolve food-finding agents.")
    p.add_argument("--generations", type=int, default=40)
    p.add_argument("--pop", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--svg", default="fitness.svg", help="where to write the chart")
    a = p.parse_args()

    def log(gen, best, mean):
        bar = "#" * int(best)
        print(f"gen {gen:3d}  best {best:5.1f}  mean {mean:5.1f}  {bar}")

    res = evolve(a.pop, a.generations, seed=a.seed, log=log)
    save_svg(res.history, a.svg)
    print(f"\nChart written to {a.svg}")
    rand = fitness(random_genome(random.Random(123)), [1, 2, 3, 4, 5])
    final = fitness(res.best_genome, [1, 2, 3, 4, 5])
    print(f"Fresh test lives: untrained brain {rand:.1f} food, evolved brain {final:.1f} food")
