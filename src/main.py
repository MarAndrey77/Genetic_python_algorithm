"""
Genetic algorithm for solving a small Traveling Salesman Problem (TSP).

The program generates an initial population of routes, applies selection,
crossover and mutation, then keeps the best individuals across generations.
"""

import random
from typing import Callable, List, Tuple

import pandas as pd


# Algorithm parameters
POPULATION_SIZE = 4
NUM_GENERATIONS = 100
MUTATION_PROBABILITY = 0.01

# Distance matrix
DISTANCE_MATRIX = [
    [0, 1, 6, 4, 2],
    [1, 0, 6, 10, 5],
    [6, 6, 0, 6, 5],
    [4, 10, 6, 0, 7],
    [2, 5, 5, 7, 0],
]

CITY_NAMES = [f"Город {i}" for i in range(1, 6)]
Route = List[int]
Population = List[Route]


def create_initial_population(population_size: int, number_of_cities: int) -> Population:
    """Creates an initial population of random routes."""
    return [random.sample(range(number_of_cities), number_of_cities) for _ in range(population_size)]


def print_distance_matrix() -> None:
    """Prints the distance matrix as a formatted table."""
    dataframe = pd.DataFrame(DISTANCE_MATRIX, index=CITY_NAMES, columns=CITY_NAMES)
    print("\nМатрица расстояний:")
    print(dataframe)


def calculate_route_distance(route: Route) -> int:
    """
    Calculates the full length of a route.

    The route is cyclic: after the last city, the path returns to the first city.
    """
    total_distance = 0

    for index in range(len(route) - 1):
        total_distance += DISTANCE_MATRIX[route[index]][route[index + 1]]

    total_distance += DISTANCE_MATRIX[route[-1]][route[0]]
    return total_distance


def calculate_choice_probability(population: Population, individual_index: int) -> float:
    """
    Calculates the probability of selecting an individual for crossover.

    The shorter the route, the higher its selection chance.
    """
    distances = [calculate_route_distance(individual) for individual in population]
    total_distance = sum(distances)

    if total_distance == 0:
        return 1.0 / len(population)

    return (total_distance - distances[individual_index]) / total_distance


def select_parent(population: Population) -> Route:
    """Selects one parent according to calculated probabilities."""
    probabilities = [
        calculate_choice_probability(population, index)
        for index in range(len(population))
    ]
    selected_index = random.choices(
        range(len(population)),
        weights=probabilities,
        k=1,
    )[0]
    return population[selected_index].copy()


def crossover(parent_1: Route, parent_2: Route) -> Tuple[Route, Route]:
    """Performs a two-point crossover for permutation-based routes."""
    route_length = len(parent_1)
    point_1, point_2 = sorted(random.sample(range(1, route_length), 2))

    fragment_1 = parent_1[point_1:point_2]
    fragment_2 = parent_2[point_1:point_2]

    child_1 = [None] * route_length
    child_2 = [None] * route_length

    child_1[point_1:point_2] = fragment_2
    child_2[point_1:point_2] = fragment_1

    def fill_child(child: List[int], parent: Route, fragment: Route) -> Route:
        start_number = fragment[1] if len(fragment) >= 2 else fragment[0]
        start_index = parent.index(start_number)

        numbers_to_insert = []
        current_index = start_index

        while len(numbers_to_insert) < route_length - len(fragment):
            if parent[current_index] not in fragment:
                numbers_to_insert.append(parent[current_index])
            current_index = (current_index + 1) % route_length

        insert_index = 0
        for index in range(route_length):
            if child[index] is None:
                child[index] = numbers_to_insert[insert_index]
                insert_index += 1

        return child

    child_1 = fill_child(child_1, parent_1, fragment_2)
    child_2 = fill_child(child_2, parent_2, fragment_1)

    return child_1, child_2


def mutate(route: Route) -> Route:
    """Randomly swaps two cities in a route with a given probability."""
    mutated_route = route.copy()

    if random.random() < MUTATION_PROBABILITY:
        position_1, position_2 = random.sample(range(len(mutated_route)), 2)
        mutated_route[position_1], mutated_route[position_2] = (
            mutated_route[position_2],
            mutated_route[position_1],
        )

    return mutated_route


def reduce_population(
    population: Population,
    fitness_function: Callable[[Route], int],
    target_size: int,
) -> Population:
    """Keeps only the best individuals in the population."""
    return sorted(population, key=fitness_function)[:target_size]


def format_route(route: Route) -> str:
    """Converts route indexes to human-readable city names."""
    return " -> ".join(CITY_NAMES[index] for index in route) + f" -> {CITY_NAMES[route[0]]}"


def run_genetic_algorithm() -> Tuple[Route, int]:
    """Runs the genetic algorithm and returns the best route and its distance."""
    population = create_initial_population(POPULATION_SIZE, len(DISTANCE_MATRIX))

    print("Начальная популяция:")
    for index, route in enumerate(population, start=1):
        print(f"Перестановка {index}: {route} | длина = {calculate_route_distance(route)}")

    print_distance_matrix()

    print("\n" + "=" * 60)
    print("ЗАПУСК ГЕНЕТИЧЕСКОГО АЛГОРИТМА")
    print("=" * 60)

    best_route = None
    best_distance = float("inf")
    improvement_history = []

    for generation in range(1, NUM_GENERATIONS + 1):
        offspring = []

        for _ in range(POPULATION_SIZE):
            parent_1 = select_parent(population)
            parent_2 = select_parent(population)
            child_1, child_2 = crossover(parent_1, parent_2)
            offspring.extend([child_1, child_2])

        mutated_offspring = [mutate(individual) for individual in offspring]
        extended_population = population + mutated_offspring
        population = reduce_population(
            extended_population,
            calculate_route_distance,
            POPULATION_SIZE,
        )

        current_best = min(population, key=calculate_route_distance)
        current_distance = calculate_route_distance(current_best)

        if current_distance < best_distance:
            best_distance = current_distance
            best_route = current_best.copy()
            improvement_history.append((generation, best_distance))

        print(f"\n--- Поколение {generation} ---")
        print(f"Создано потомков: {len(offspring)}")
        print(f"Расширенная популяция: {len(extended_population)} особей")
        print(f"Сокращенная популяция: {len(population)} особей")
        print(f"Лучший маршрут в поколении: {current_best} | длина = {current_distance}")
        print(f"Глобальный лучший: {best_route} | длина = {best_distance}")

    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ РАБОТЫ АЛГОРИТМА")
    print("=" * 60)

    print(f"\nЛучший маршрут: {best_route}")
    print(f"Маршрут по городам: {format_route(best_route)}")
    print(f"Минимальная длина маршрута: {best_distance}")

    print("\nИстория улучшений:")
    print("-" * 40)
    for generation, distance in improvement_history:
        print(f"Поколение {generation}: длина = {distance}")

    return best_route, int(best_distance)


if __name__ == "__main__":
    run_genetic_algorithm()
