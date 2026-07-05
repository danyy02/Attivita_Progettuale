
from __future__ import annotations

import re
import random
from typing import List, Optional, Tuple

from game import (
    DIGITS,
    EQUAL,
    EQ_LENGTH,
    OPS,
    feedback_pattern,
    is_valid_equation,
)

VOCABULARY: List[str] = list(DIGITS + OPS + EQUAL)

Individual = List[str]   # genotype: exactly EQ_LENGTH tokens

# Structural templates for semi-structured initialisation.
# 'D' = digit, 'O' = operator, 'E' = '='
_TEMPLATES: List[List[str]] = [
    ["D", "D", "O", "D", "D", "E", "D", "D"],  # aa op bb = cc   e.g. 48-32=16
    ["D", "O", "D", "D", "E", "D", "D", "D"],  # a op bb = ccc   e.g. 1+99=100
    ["D", "D", "O", "D", "E", "D", "D", "D"],  # aa op b = ccc   e.g. 99+2=101
    ["D", "D", "D", "O", "D", "D", "E", "D"],  # aaa op bb = c   e.g. 100-99=1
    ["D", "O", "D", "O", "D", "E", "D", "D"],  # a op b op c = dd  e.g. 4*3-2=10
    ["D", "D", "O", "D", "O", "D", "E", "D"],  # aa op b op c = d  e.g. 12-3-4=5
    ["D", "O", "D", "D", "O", "D", "E", "D"],  # a op bb op c = d
]



def _random_individual() -> Individual:
    """
    Generate one individual from the vocabulary.

    80 % of the time: uses a structural template to ensure the initial
    population contains plausible-looking strings (better FDC from gen 0).
    20 % of the time: fully random — guarantees genetic diversity.
    """
    if random.random() < 0.2:
        return [random.choice(VOCABULARY) for _ in range(EQ_LENGTH)]
    template = random.choice(_TEMPLATES)
    ind: Individual = []
    for t in template:
        if t == "D":
            ind.append(random.choice(list(DIGITS)))
        elif t == "O":
            ind.append(random.choice(list(OPS)))
        else:
            ind.append(EQUAL)
    return ind


def _extract_constraints(
    known_feedback: List[Tuple[str, str]],
) -> Tuple[dict, dict, set, List[str]]:
    """
    Derive hard constraints from accumulated G/P/B feedback.

    Returns:
        green      : {pos -> char}   positions that are fixed (Green).
        purple_pos : {char -> set}   positions where char is FORBIDDEN (Purple).
        black      : set             chars that must not appear anywhere.
        safe_vocab : list            vocabulary minus black chars.
    """
    green: dict = {}
    purple_chars: List[str] = []
    purple_pos: dict = {}
    black: set = set()

    for guess, pattern in known_feedback:
        for i, (ch, mark) in enumerate(zip(guess, pattern)):
            if mark == "G":
                green[i] = ch
            elif mark == "P":
                if ch not in purple_chars:
                    purple_chars.append(ch)
                purple_pos.setdefault(ch, set()).add(i)
            else:  # B
                if ch not in green.values() and ch not in purple_chars:
                    black.add(ch)

    safe_vocab = [c for c in VOCABULARY if c not in black] or list(VOCABULARY)
    return green, purple_pos, black, safe_vocab


def _repair(
    ind: Individual,
    green: dict,
    purple_pos: dict,
    black: set,
    safe_vocab: List[str],
) -> Individual:
    """
    Enforce hard constraints on an individual after crossover or mutation.

    1. Green positions are restored to the forced character (never changed).
    2. Black characters are replaced by a random safe character.
    3. Purple characters at their forbidden positions are replaced.
    """
    ind = ind[:]

    for pos, ch in green.items():
        ind[pos] = ch

    for i in range(EQ_LENGTH):
        if i not in green and ind[i] in black:
            ind[i] = random.choice(safe_vocab)

    for i in range(EQ_LENGTH):
        if i not in green:
            ch = ind[i]
            if ch in purple_pos and i in purple_pos[ch]:
                alternatives = [
                    c for c in safe_vocab
                    if not (c in purple_pos and i in purple_pos[c])
                ]
                ind[i] = random.choice(alternatives) if alternatives else random.choice(safe_vocab)

    return ind


def _seeded_individual(
    known_feedback: List[Tuple[str, str]],
    green: Optional[dict] = None,
    purple_pos: Optional[dict] = None,
    black: Optional[set] = None,
    safe_vocab: Optional[List[str]] = None,
) -> Individual:
    """
    Generate an individual that respects ALL constraints from feedback.

    Constraint rules (same as a human player would apply):
        Green  (G): character is forced at that position.
        Purple (P): character must appear somewhere, but NOT at its
                    forbidden positions.
        Black  (B): character must not appear anywhere.

    This is NOT cheating — it uses only the G/P/B information the GA
    already received, exactly like a human who remembers past guesses.
    """
    if green is None:
        green, purple_pos, black, safe_vocab = _extract_constraints(known_feedback)

    purple_chars = list(purple_pos.keys()) if purple_pos else []

    ind = _random_individual()[:]
    ind = _repair(ind, green, purple_pos or {}, black or set(), safe_vocab or list(VOCABULARY))

    for ch in purple_chars:
        if ch not in ind:
            forbidden = purple_pos.get(ch, set()) if purple_pos else set()
            available = [
                i for i in range(EQ_LENGTH)
                if i not in green and i not in forbidden
                and ind[i] not in (black or set())
            ]
            if available:
                ind[random.choice(available)] = ch

    return ind



def _syntactic_score(eq: str) -> float:
    """
    Graduated syntactic fitness — prevents a flat landscape.

    Rewards strings that are progressively closer to being well-formed
    Nerdle equations, even when they are not yet mathematically valid.
    Score range: [0, 28].
    """
    if len(eq) != EQ_LENGTH:
        return 0.0

    score = 2.0

    eq_count = eq.count(EQUAL)
    if eq_count != 1:
        return score
    score += 5.0

    eq_pos = eq.index(EQUAL)
    if not (1 <= eq_pos <= 6):
        return score
    score += 3.0

    lhs = eq[:eq_pos]
    rhs = eq[eq_pos + 1:]

    if all(c in DIGITS for c in rhs) and rhs:
        score += 4.0
        if not (len(rhs) > 1 and rhs[0] == "0"):
            score += 3.0

    if not lhs:
        return score

    if lhs[0] not in OPS:
        score += 3.0
    if lhs[-1] not in OPS:
        score += 3.0
    if not re.search(r"[+\-*/][+\-*/]", lhs):
        score += 5.0

    return score


def _feedback_score(eq: str, known_feedback: List[Tuple[str, str]]) -> float:
    """
    Reward an equation for matching the observed G/P/B feedback patterns.

    For each past (guess, pattern) pair, compare the pattern the equation
    would produce against the observed pattern.  Matching marks score
    positively; the gradient guides the population toward the hidden target.
    """
    score = 0.0
    for guess, expected in known_feedback:
        actual = feedback_pattern(guess, eq)
        for a_mark, e_mark in zip(actual, expected):
            if a_mark == e_mark:
                score += 6.0 if e_mark == "G" else 3.0 if e_mark == "P" else 1.0
    return score


def _is_degenerate(eq: str) -> bool:
    """
    Return True for trivially uninteresting equations.

    Equations where a zero operand collapses the entire expression
    (e.g. 0*X=0, X*0=0) or where the result is 0 are valid Nerdle
    equations but extremely easy to generate and therefore dominate
    the population without providing useful information.
    """
    if eq.endswith("=0"):
        return True
    if "=" not in eq:
        return False
    lhs = eq.split("=")[0]
    return "0*" in lhs or "*0" in lhs


def compute_fitness(
    individual: Individual,
    known_feedback: List[Tuple[str, str]],
) -> float:
    """
    Multi-level fitness function.

    Level 0 — Syntactic  (0–28 pts) : well-formed string gradient.
    Level 1 — Semantic   (+20 pts)  : passes full Nerdle validation.
    Level 1b— Degeneracy (−15 pts)  : penalty for trivial zero equations.
    Level 2 — Feedback   (0–N pts)  : consistent with observed G/P/B.
    """
    eq = "".join(individual)
    score = _syntactic_score(eq)

    if not is_valid_equation(eq):
        return score

    score += 20.0

    if _is_degenerate(eq):
        score -= 15.0

    if known_feedback:
        score += _feedback_score(eq, known_feedback)

    return score


def _satisfies_all_feedback(
    eq: str,
    known_feedback: List[Tuple[str, str]],
) -> bool:
    """True iff eq reproduces every observed feedback pattern exactly."""
    for guess, pattern in known_feedback:
        if feedback_pattern(guess, eq) != pattern:
            return False
    return True



def tournament_select(
    population: List[Individual],
    fitnesses: List[float],
    k: int = 3,
) -> Individual:
    """
    Tournament selection: sample k individuals, return a copy of the best.

    Smaller k → more diversity, lower selective pressure.
    Larger  k → faster convergence, higher risk of premature convergence.
    """
    contestants = random.sample(range(len(population)), k)
    winner = max(contestants, key=lambda i: fitnesses[i])
    return population[winner][:]


def homologous_crossover(
    p1: Individual,
    p2: Individual,
) -> Tuple[Individual, Individual]:
  
    def _find_eq(ind: Individual) -> int:
        try:
            return ind.index(EQUAL)
        except ValueError:
            return EQ_LENGTH // 2

    eq1, eq2 = _find_eq(p1), _find_eq(p2)

    if random.random() < 0.5 and min(eq1, eq2) > 1:
        cut = random.randint(1, min(eq1, eq2) - 1)
        c1 = p1[:cut] + p2[cut:eq2] + [EQUAL] + p1[eq1 + 1:]
        c2 = p2[:cut] + p1[cut:eq1] + [EQUAL] + p2[eq2 + 1:]
        return _fix(c1), _fix(c2)

    min_rhs = min(EQ_LENGTH - eq1 - 1, EQ_LENGTH - eq2 - 1)
    if min_rhs > 1:
        cut = random.randint(1, min_rhs - 1)
        c1 = p1[: eq1 + 1] + p2[eq2 + 1 + cut:]
        c2 = p2[: eq2 + 1] + p1[eq1 + 1 + cut:]
        return _fix(c1), _fix(c2)

    point = random.randint(1, EQ_LENGTH - 1)
    return p1[:point] + p2[point:], p2[:point] + p1[point:]


def _fix(ind: Individual) -> Individual:
    """Pad or trim to exactly EQ_LENGTH."""
    while len(ind) < EQ_LENGTH:
        ind.append(random.choice(VOCABULARY))
    return ind[:EQ_LENGTH]


def domain_aware_mutate(individual: Individual, pm: float = 0.15) -> Individual:
    """
    Domain-aware mutation.

    Respects token types to avoid wasting evaluations on obvious mismatches:
        digit    → replaced by another digit
        operator → replaced by another operator
        '='      → position shifted (structural mutation)

    With probability 0.05 per position, applies an escape mutation
    (fully random replacement) to escape local optima.
    """
    child = individual[:]
    for i in range(EQ_LENGTH):
        if random.random() >= pm:
            continue
        cur = child[i]
        if cur == EQUAL:
            new_pos = max(1, min(EQ_LENGTH - 2, i + random.choice([-1, 1, 2])))
            child[i] = random.choice(VOCABULARY)
            child[new_pos] = EQUAL
        elif random.random() < 0.05:          # escape mutation
            child[i] = random.choice(VOCABULARY)
        elif cur in DIGITS:
            child[i] = random.choice(list(DIGITS))
        elif cur in OPS:
            child[i] = random.choice(list(OPS))
        else:
            child[i] = random.choice(VOCABULARY)
    return child



class GeneticNerdleSolver:
   

    def __init__(
        self,
        pop_size: int = 150,
        max_generations: int = 300,
        tournament_k: int = 3,
        elite_size: int = 2,
        pc: float = 0.8,
        pm: float = 0.15,
    ) -> None:
        self.pop_size = pop_size
        self.max_generations = max_generations
        self.tournament_k = tournament_k
        self.elite_size = elite_size
        self.pc = pc
        self.pm = pm

        self.known_feedback: List[Tuple[str, str]] = []
        self.last_stats: dict = {}


    def reset(self) -> None:
        """Reset state for a new game."""
        self.known_feedback = []
        self.last_stats = {}

    def apply_feedback(self, guess: str, pattern: str) -> None:
        """Record the G/P/B feedback received after a guess."""
        self.known_feedback.append((guess, pattern))

    def choose_next_guess(self, round_index: int) -> str:
       
        return self._run_ga()


    def _run_ga(self) -> str:
        
        if self.known_feedback:
            population: List[Individual] = [
                _seeded_individual(self.known_feedback)
                if random.random() < 0.6
                else _random_individual()
                for _ in range(self.pop_size)
            ]
        else:
            population = [_random_individual() for _ in range(self.pop_size)]

        fitnesses = [compute_fitness(ind, self.known_feedback) for ind in population]
        fitness_history: List[Tuple[int, float, float, float]] = []
        stagnation = 0
        prev_best  = -1.0

        if self.known_feedback:
            _green, _purple_pos, _black, _safe_vocab = _extract_constraints(self.known_feedback)
        else:
            _green, _purple_pos, _black, _safe_vocab = {}, {}, set(), list(VOCABULARY)

        for gen in range(self.max_generations):
            best_f = max(fitnesses)
            avg_f  = sum(fitnesses) / self.pop_size
            valid_pct = sum(
                1 for ind in population if is_valid_equation("".join(ind))
            ) / self.pop_size
            fitness_history.append((gen, best_f, avg_f, valid_pct))

            best_idx = max(range(self.pop_size), key=lambda i: fitnesses[i])
            best_eq  = "".join(population[best_idx])
            if (
                is_valid_equation(best_eq)
                and not _is_degenerate(best_eq)
                and _satisfies_all_feedback(best_eq, self.known_feedback)
            ):
                self._save_stats(gen + 1, best_f, avg_f, valid_pct, fitness_history)
                return best_eq

            if best_f > prev_best:
                prev_best  = best_f
                stagnation = 0
            else:
                stagnation += 1
            if stagnation >= 40 and self.known_feedback:
                n_fresh = self.pop_size // 3
                for idx in sorted(
                    range(self.pop_size), key=lambda i: fitnesses[i]
                )[:n_fresh]:
                    population[idx] = _seeded_individual(self.known_feedback)
                    fitnesses[idx]  = compute_fitness(
                        population[idx], self.known_feedback
                    )
                stagnation = 0

            elite_idx = sorted(
                range(self.pop_size), key=lambda i: fitnesses[i], reverse=True
            )[: self.elite_size]
            offspring: List[Individual] = [population[i][:] for i in elite_idx]

            while len(offspring) < self.pop_size:
                p1 = tournament_select(population, fitnesses, self.tournament_k)
                p2 = tournament_select(population, fitnesses, self.tournament_k)
                if random.random() < self.pc:
                    c1, c2 = homologous_crossover(p1, p2)
                else:
                    c1, c2 = p1[:], p2[:]
                c1 = _repair(domain_aware_mutate(c1, self.pm), _green, _purple_pos, _black, _safe_vocab)
                offspring.append(c1)
                if len(offspring) < self.pop_size:
                    c2 = _repair(domain_aware_mutate(c2, self.pm), _green, _purple_pos, _black, _safe_vocab)
                    offspring.append(c2)

            population = offspring[: self.pop_size]
            fitnesses  = [compute_fitness(ind, self.known_feedback) for ind in population]

        best_f    = max(fitnesses)
        avg_f     = sum(fitnesses) / self.pop_size
        valid_pct = sum(
            1 for ind in population if is_valid_equation("".join(ind))
        ) / self.pop_size
        self._save_stats(
            self.max_generations, best_f, avg_f, valid_pct, fitness_history
        )

        valid_consistent = [
            "".join(ind) for ind in population
            if is_valid_equation("".join(ind))
            and not _is_degenerate("".join(ind))
            and _satisfies_all_feedback("".join(ind), self.known_feedback)
        ]
        if valid_consistent:
            return max(
                valid_consistent,
                key=lambda e: _feedback_score(e, self.known_feedback),
            )

        valid_consistent_any = [
            "".join(ind) for ind in population
            if is_valid_equation("".join(ind))
            and _satisfies_all_feedback("".join(ind), self.known_feedback)
        ]
        if valid_consistent_any:
            return max(
                valid_consistent_any,
                key=lambda e: _feedback_score(e, self.known_feedback),
            )

        valid_any = [
            "".join(ind) for ind in population
            if is_valid_equation("".join(ind)) and not _is_degenerate("".join(ind))
        ]
        if valid_any:
            return random.choice(valid_any)

        valid_last = [
            "".join(ind) for ind in population
            if is_valid_equation("".join(ind))
        ]
        if valid_last:
            return random.choice(valid_last)

        best_idx = max(range(self.pop_size), key=lambda i: fitnesses[i])
        return "".join(population[best_idx])

    def _save_stats(
        self,
        generations: int,
        best_fitness: float,
        avg_fitness: float,
        valid_pct: float,
        fitness_history: list,
    ) -> None:
        self.last_stats = {
            "generations": generations,
            "best_fitness": best_fitness,
            "avg_fitness": avg_fitness,
            "valid_pct": valid_pct,
            "fitness_history": fitness_history,
        }
