import random

import evolve as e


def test_wrap_delta_takes_short_way_round():
    assert e.wrap_delta(1, 99) == -2
    assert e.wrap_delta(99, 1) == 2


def test_genome_length_and_think_range():
    g = e.random_genome(random.Random(1))
    assert len(g) == e.GENOME_LEN
    out = e.think(g, (0.3, -0.5, 0.9))
    assert len(out) == 2 and all(-1 <= o <= 1 for o in out)


def test_live_is_deterministic():
    g = e.random_genome(random.Random(2))
    assert e.live(g, 7) == e.live(g, 7)


def test_mutation_and_crossover_keep_length():
    rng = random.Random(3)
    a, b = e.random_genome(rng), e.random_genome(rng)
    assert len(e.mutate(e.crossover(a, b, rng), rng)) == e.GENOME_LEN


def test_evolution_improves_over_random_brains():
    res = e.evolve(pop_size=40, generations=25, seed=1)
    assert res.history[-1][0] > res.history[0][1] * 1.5
