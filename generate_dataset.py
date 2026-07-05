
from __future__ import annotations

from typing import Set

from game import OPS, _evaluate_expression, is_valid_equation


OUTPUT_FILE = "valid_nerdle_equations.txt"


def generate_valid_equations() -> Set[str]:
    
    equations: Set[str] = set()

    max_term = 1000

    print("Phase 1/2: scanning binary expressions a op b")
    for a in range(max_term + 1):
        if a % 5 == 0:
            progress = (a / max_term) * 100
            print(f"\r  Binary progress: {progress:5.1f}% (a={a:02d})", end="")

        a_str = str(a)
        for b in range(max_term + 1):
            b_str = str(b)
            for op in OPS:
                expr = f"{a_str}{op}{b_str}"

                lhs_val = _evaluate_expression(expr)
                if lhs_val is None:
                    continue

                eq = f"{expr}={lhs_val}"
                if len(eq) == 8 and is_valid_equation(eq):
                    equations.add(eq)

    print("\r  Binary progress: 100.0%".ljust(40))

    print("Phase 2/2: scanning ternary expressions a op1 b op2 c")
    for a in range(max_term + 1):
        if a % 5 == 0:
            progress = (a / max_term) * 100
            print(f"\r  Ternary progress: {progress:5.1f}% (a={a:02d})", end="")

        a_str = str(a)
        len_a = len(a_str)

        for b in range(max_term + 1):
            b_str = str(b)
            len_b = len(b_str)

            for c in range(max_term + 1):
                c_str = str(c)
                len_c = len(c_str)

                # LHS length is len(a) + 1 + len(b) + 1 + len(c).
                # We need len(LHS) + 1 + len(RHS) == 8 and len(RHS) >= 1,
                # so len(LHS) must be <= 7.
                lhs_len_min = len_a + 1 + len_b + 1 + len_c
                if lhs_len_min > 7:
                    continue

                for op1 in OPS:
                    for op2 in OPS:
                        expr = f"{a_str}{op1}{b_str}{op2}{c_str}"

                        lhs_val = _evaluate_expression(expr)
                        if lhs_val is None:
                            continue

                        eq = f"{expr}={lhs_val}"
                        if len(eq) == 8 and is_valid_equation(eq):
                            equations.add(eq)

    print("\r  Ternary progress: 100.0%".ljust(40))

    return equations


def main() -> None:
    print("Generating full Nerdle equation dataset...")
    equations = generate_valid_equations()
    print(f"Total valid equations found: {len(equations)}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for eq in sorted(equations):
            f.write(eq + "\n")

    print(f"Saved equations to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

