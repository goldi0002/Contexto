# Evolving agents

Creatures learn to find food through mutation and selection. There is no
gradient descent and no training data.

- Each creature has a tiny brain: 3 sensors -> 6 hidden units -> turn and speed.
- Its **genome** is the brain's weights (26 numbers).
- A creature lives 200 steps in a wrapping world with 12 food pellets.
  Fitness is the food it eats.
- Each generation: tournament selection, uniform crossover, Gaussian mutation,
  and the 2 best survive unchanged (elitism).

## Run

    cd evolving_agents
    python3 evolve.py --generations 40     # prints progress, writes fitness.svg
    python3 -m pytest -q                   # tests

Standard library only. Python 3.9+.

## What to try

Change `N_FOOD`, `STEPS`, or the mutation rate in `evolve.py` and watch how
learning speed changes. Add a new sensor (for example, the second-nearest food)
by raising `N_IN` and extending the sensor tuple in `live()`.
