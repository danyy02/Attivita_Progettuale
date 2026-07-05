from collections import Counter
from typing import Iterable, List, Optional


DIGITS = "0123456789"
OPS = "+-*/"
EQUAL = "="
EQ_LENGTH = 8


def _has_valid_chars(equation: str) -> bool:
    """Check length, allowed chars, and exactly one '='."""
    if len(equation) != EQ_LENGTH:
        return False
    allowed = set(DIGITS + OPS + EQUAL)
    if any(ch not in allowed for ch in equation):
        return False
    if equation.count(EQUAL) != 1:
        return False
    if equation[0] == EQUAL or equation[-1] == EQUAL:
        return False
    return True


def _no_unary_minus(expr: str) -> bool:
    """Forbid unary minus (e.g. '-5+3' or '3*-2')."""
    for i, ch in enumerate(expr):
        if ch == "-":
            if i == 0:
                return False
            if expr[i - 1] in OPS + EQUAL:
                return False
    return True


def _tokenize(expr: str) -> Optional[List[str]]:
    """
    Tokenize expression into numbers and operators.

    Enforces:
    - no leading zeros (except number '0')
    - no consecutive operators
    - no trailing operator
    """
    tokens: List[str] = []
    current_digits: List[str] = []

    def flush_number() -> bool:
        if not current_digits:
            return False
        num_str = "".join(current_digits)
        # Nerdle: no leading zeros like '05' (but '0' is allowed)
        if len(num_str) > 1 and num_str[0] == "0":
            return False
        tokens.append(num_str)
        current_digits.clear()
        return True

    last_was_op = True  # expression must start with a number, not operator
    for ch in expr:
        if ch in DIGITS:
            current_digits.append(ch)
            last_was_op = False
        elif ch in OPS:
            if last_was_op:
                return None
            if not flush_number():
                return None
            tokens.append(ch)
            last_was_op = True
        else:
            return None

    if not flush_number():
        return None
    if tokens and tokens[-1] in OPS:
        return None

    return tokens


def _eval_tokens(tokens: List[str]) -> Optional[int]:
   
    # First pass: handle * and /
    values: List[int] = []
    ops_stack: List[str] = []

    def apply_op(a: int, b: int, op: str) -> Optional[int]:
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            if b == 0:
                return None
            if a % b != 0:
                return None
            return a // b
        return None

    num_tokens: List[object] = []
    for t in tokens:
        if t in OPS:
            num_tokens.append(t)
        else:
            try:
                num_tokens.append(int(t))
            except ValueError:
                return None

    i = 0
    while i < len(num_tokens):
        token = num_tokens[i]
        if isinstance(token, int):
            if not ops_stack:
                values.append(token)
            else:
                op = ops_stack[-1]
                if op in ("*", "/"):
                    ops_stack.pop()
                    a = values.pop()
                    b = token
                    res = apply_op(a, b, op)
                    if res is None:
                        return None
                    values.append(res)
                else:
                    values.append(token)
        else:
            ops_stack.append(token)
        i += 1

    result = values[0]
    val_idx = 1
    for op in ops_stack:
        if op not in ("+", "-"):
            return None
        b = values[val_idx]
        val_idx += 1
        res = apply_op(result, b, op)
        if res is None:
            return None
        result = res

    return result


def _evaluate_expression(expr: str) -> Optional[int]:
    """Safely evaluate a Nerdle-style expression string."""
    if not _no_unary_minus(expr):
        return None
    tokens = _tokenize(expr)
    if tokens is None:
        return None
    return _eval_tokens(tokens)


def is_valid_equation(equation: str) -> bool:
   
    if not _has_valid_chars(equation):
        return False

    lhs, rhs = equation.split(EQUAL)
    if not lhs or not rhs:
        return False

    if not all(ch in DIGITS for ch in rhs):
        return False
    if len(rhs) > 1 and rhs[0] == "0":
        return False
    try:
        rhs_value = int(rhs)
    except ValueError:
        return False
    if rhs_value < 0:
        return False

    lhs_value = _evaluate_expression(lhs)
    if lhs_value is None:
        return False
    if lhs_value < 0:
        return False

    return lhs_value == rhs_value


def feedback_pattern(guess: str, target: str) -> str:
    """
    Compute Nerdle feedback pattern between guess and target.

    Returns string of length 8 over:
    - 'G' = Green (correct char, correct position)
    - 'P' = Purple (correct char, wrong position)
    - 'B' = Black (char not present)
    """
    assert len(guess) == EQ_LENGTH and len(target) == EQ_LENGTH

    result = ["B"] * EQ_LENGTH

    remaining_target_counts: Counter[str] = Counter()
    for i, (g_ch, t_ch) in enumerate(zip(guess, target)):
        if g_ch == t_ch:
            result[i] = "G"
        else:
            remaining_target_counts[t_ch] += 1

    for i, g_ch in enumerate(guess):
        if result[i] == "G":
            continue
        if remaining_target_counts[g_ch] > 0:
            result[i] = "P"
            remaining_target_counts[g_ch] -= 1

    return "".join(result)


def filter_candidates_by_feedback(
    candidates: Iterable[str],
    guess: str,
    pattern: str,
) -> List[str]:
   
    return [c for c in candidates if feedback_pattern(guess, c) == pattern]


def generate_all_equations(
    max_term: int = 99,
    include_three_terms: bool = True,
) -> List[str]:
   
    equations: set[str] = set()

    for a in range(max_term + 1):
        for b in range(max_term + 1):
            for op in OPS:
                expr = f"{a}{op}{b}"
                lhs_value = _evaluate_expression(expr)
                if lhs_value is None:
                    continue
                eq = f"{expr}={lhs_value}"
                if is_valid_equation(eq):
                    equations.add(eq)

    if include_three_terms:
        for a in range(max_term + 1):
            for b in range(max_term + 1):
                for c in range(max_term + 1):
                    for op1 in OPS:
                        for op2 in OPS:
                            expr = f"{a}{op1}{b}{op2}{c}"
                            lhs_value = _evaluate_expression(expr)
                            if lhs_value is None:
                                continue
                            eq = f"{expr}={lhs_value}"
                            if is_valid_equation(eq):
                                equations.add(eq)

    return [eq for eq in equations if len(eq) == EQ_LENGTH]
