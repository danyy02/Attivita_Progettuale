from __future__ import annotations

import random
import time
from pathlib import Path
from typing import List, Optional, Tuple

from game import EQ_LENGTH, feedback_pattern, generate_all_equations, is_valid_equation
from ga_solver import GeneticNerdleSolver


def _is_degenerate(eq: str) -> bool:
   
    if eq.endswith("=0"):
        return True
    lhs = eq.split("=")[0]
    if "0*" in lhs or "*0" in lhs or lhs.startswith("0/"):
        return True
    return False


def _load_target_pool() -> List[str]:
   
    dataset_path = Path(__file__).parent / "valid_nerdle_equations.txt"
    if dataset_path.exists():
        eqs = [
            line.strip()
            for line in dataset_path.read_text(encoding="utf-8").splitlines()
            if len(line.strip()) == EQ_LENGTH and not _is_degenerate(line.strip())
        ]
        if eqs:
            return eqs
    # Fallback: generate a small set on-the-fly
    print("  [info] Generating target pool (one-time, ~30 s)…")
    all_eqs = generate_all_equations(max_term=50, include_three_terms=True)
    return [e for e in all_eqs if not _is_degenerate(e)]


def play_single_game(
    solver: GeneticNerdleSolver,
    target: Optional[str] = None,
    target_pool: Optional[List[str]] = None,
    max_rounds: int = 6,
    verbose: bool = True,
) -> Tuple[bool, int, str, List[dict]]:
   
    solver.reset()

    if target is None:
        pool = target_pool or _load_target_pool()
        target = random.choice(pool)

    if verbose:
        print(f"  Target (hidden from GA): {target}")

    round_stats: List[dict] = []

    for round_idx in range(max_rounds):
        t0 = time.perf_counter()
        guess = solver.choose_next_guess(round_idx)
        elapsed = time.perf_counter() - t0

        pattern = feedback_pattern(guess, target)
        st = dict(solver.last_stats)

        round_stats.append({
            "round":        round_idx + 1,
            "guess":        guess,
            "pattern":      pattern,
            "elapsed_s":    elapsed,
            "generations":  st.get("generations", 0),
            "best_fitness": st.get("best_fitness", 0.0),
            "avg_fitness":  st.get("avg_fitness", 0.0),
            "valid_pct":    st.get("valid_pct", 0.0),
        })

        if verbose:
            if round_idx == 0:
                info = "no feedback (round 0)"
            else:
                info = (
                    f"gens={st.get('generations', '-'):>3}  "
                    f"best={st.get('best_fitness', 0):.1f}  "
                    f"valid={st.get('valid_pct', 0):.0%}  "
                    f"t={elapsed:.2f}s"
                )
            print(f"  Round {round_idx + 1}: {guess}  {pattern}  [{info}]")

        if guess == target:
            if verbose:
                print(f"  ✓ Solved in {round_idx + 1} move(s)!\n")
            return True, round_idx + 1, target, round_stats

        solver.apply_feedback(guess, pattern)

    if verbose:
        print(f"  ✗ Failed. Target was: {target}\n")
    return False, max_rounds, target, round_stats


def run_simulation(
    num_games: int = 10,
    max_rounds: int = 6,
    pop_size: int = 150,
    max_generations: int = 300,
    tournament_k: int = 3,
    elite_size: int = 2,
    pc: float = 0.8,
    pm: float = 0.15,
    verbose: bool = True,
) -> None:
    """Run N games and print an aggregate performance report."""
    print("=" * 60)
    print("  Nerdle — Genetic Algorithm Simulation")
    print("  (solver works from vocabulary only — no equation list)")
    print("=" * 60)
    print(f"  pop_size       : {pop_size}")
    print(f"  max_generations: {max_generations}")
    print(f"  tournament_k   : {tournament_k}")
    print(f"  elite_size     : {elite_size}")
    print(f"  pc / pm        : {pc} / {pm}")
    print(f"  games          : {num_games}")
    print("=" * 60)

    target_pool = _load_target_pool()
    print(f"  Target pool size (simulation only): {len(target_pool)}\n")

    solver = GeneticNerdleSolver(
        pop_size=pop_size,
        max_generations=max_generations,
        tournament_k=tournament_k,
        elite_size=elite_size,
        pc=pc,
        pm=pm,
    )

    successes = 0
    rounds_on_wins = 0
    gen_samples:   List[float] = []
    valid_samples: List[float] = []
    time_samples:  List[float] = []

    for game_idx in range(num_games):
        print(f"{'─'*60}")
        print(f"  Game {game_idx + 1}/{num_games}")
        success, rounds, _, stats = play_single_game(
            solver,
            target_pool=target_pool,
            max_rounds=max_rounds,
            verbose=verbose,
        )
        if success:
            successes += 1
            rounds_on_wins += rounds

        for rs in stats:
            if rs["round"] > 1:
                if rs["generations"] > 0:
                    gen_samples.append(rs["generations"])
                valid_samples.append(rs["valid_pct"])
                time_samples.append(rs["elapsed_s"])

    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"  Success rate      : {successes}/{num_games}  ({successes/num_games:.0%})")
    if successes:
        print(f"  Avg rounds (wins) : {rounds_on_wins/successes:.2f}")
    if gen_samples:
        print(f"  Avg GA generations: {sum(gen_samples)/len(gen_samples):.1f}")
    if valid_samples:
        print(f"  Avg valid indivs  : {sum(valid_samples)/len(valid_samples):.1%}")
    if time_samples:
        print(f"  Avg time / round  : {sum(time_samples)/len(time_samples):.2f} s")
    print("=" * 60)


if __name__ == "__main__":
    run_simulation(
        num_games=50,
        max_rounds=6,
        pop_size=150,
        max_generations=300,
        tournament_k=3,
        elite_size=2,
        pc=0.8,
        pm=0.15,
        verbose=True,   
    )

## versione per test veloci
#    run_simulation(
#         num_games=50,         # Riduciamo i giochi per fare un test rapido
#         max_rounds=6,         
#         pop_size=15,          # Popolazione piccolissima
#         max_generations=20,    # Pochissimo tempo per convergere
#         tournament_k=2,       # Pressione selettiva ridotta
#         elite_size=1,         
#         pc=0.7,               
#         pm=0.01,              # Mutazione quasi inesistente (no esplorazione)
#         verbose=True,
#     )


