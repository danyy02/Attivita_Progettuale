

from __future__ import annotations

import random
import threading
from pathlib import Path
from typing import List, Optional

try:
    import customtkinter as ctk
    USE_CTK = True
except ImportError:
    import tkinter as ctk
    from tkinter import messagebox
    USE_CTK = False

from game import EQ_LENGTH, feedback_pattern, generate_all_equations
from ga_solver import GeneticNerdleSolver

COLOR_BG      = "#121212"
COLOR_GRID_BG = "#1e1e1e"
COLOR_TEXT    = "#f0f0f0"
COLOR_GREEN   = "#538d4e"
COLOR_PURPLE  = "#8e44ad"
COLOR_GRAY    = "#3a3a3c"

GRID_ROWS = 6
GRID_COLS = EQ_LENGTH


class NerdleGUI:
    def __init__(self) -> None:
        if USE_CTK:
            ctk.set_appearance_mode("dark")
            ctk.set_default_color_theme("dark-blue")
            self.root = ctk.CTk()
        else:
            self.root = ctk.Tk()

        self.root.title("Nerdle — Genetic Algorithm Solver")

        # Target pool — used ONLY to pick the hidden equation (simulation).
        # The GA solver never receives or sees this list.
        self._target_pool: List[str] = self._load_target_pool()

        # GA solver — initialised WITHOUT any equation list.
        self.solver = GeneticNerdleSolver(
            pop_size=150,
            max_generations=300,
            tournament_k=3,
            elite_size=2,
            pc=0.8,
            pm=0.15,
        )
        self.target: Optional[str] = None
        self.current_row: int = 0
        self.is_busy: bool = False
        self.last_ga_stats: dict = {}

        if USE_CTK:
            self.root.configure(fg_color=COLOR_BG)
            self.main_frame   = ctk.CTkFrame(self.root, fg_color=COLOR_BG)
            self.grid_frame   = ctk.CTkFrame(self.main_frame, fg_color=COLOR_GRID_BG)
            self.sidebar_frame = ctk.CTkFrame(self.main_frame, fg_color=COLOR_BG)
        else:
            self.root.configure(bg=COLOR_BG)
            self.main_frame   = ctk.Frame(self.root, bg=COLOR_BG)
            self.grid_frame   = ctk.Frame(self.main_frame, bg=COLOR_GRID_BG)
            self.sidebar_frame = ctk.Frame(self.main_frame, bg=COLOR_BG)

        self.main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        self.grid_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.sidebar_frame.grid(row=0, column=1, sticky="nsew")
        self.main_frame.grid_rowconfigure(0, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=3)
        self.main_frame.grid_columnconfigure(1, weight=2)

        self._build_grid()
        self._build_sidebar()
        self._center_window()

    def _build_grid(self) -> None:
        """Create the 8×6 visual Nerdle grid."""
        self.grid_cells: List[List[object]] = []
        font = ("Consolas", 24, "bold")
        for r in range(GRID_ROWS):
            row_widgets: List[object] = []
            for c in range(GRID_COLS):
                if USE_CTK:
                    lbl = ctk.CTkLabel(
                        self.grid_frame, text="", width=40, height=40,
                        corner_radius=4, fg_color=COLOR_GRID_BG,
                        text_color=COLOR_TEXT, font=font,
                    )
                else:
                    lbl = ctk.Label(
                        self.grid_frame, text="", width=2, height=1,
                        bg=COLOR_GRID_BG, fg=COLOR_TEXT, font=font,
                        relief="ridge", bd=2,
                    )
                lbl.grid(row=r, column=c, padx=4, pady=4)
                row_widgets.append(lbl)
            self.grid_cells.append(row_widgets)

    def _build_sidebar(self) -> None:
        """Create sidebar with AI dashboard and control buttons."""
        title_font = ("Segoe UI", 18, "bold")
        label_font = ("Segoe UI", 11)
        mono_font  = ("Consolas", 11)

        def _lbl(parent, text, font=label_font, anchor="w"):
            if USE_CTK:
                return ctk.CTkLabel(parent, text=text, font=font, anchor=anchor)
            return ctk.Label(parent, text=text, bg=COLOR_BG, fg=COLOR_TEXT,
                             font=font, anchor=anchor)

        def _sep():
            """Thin separator line."""
            if USE_CTK:
                f = ctk.CTkFrame(self.sidebar_frame, height=1, fg_color="#333333")
            else:
                f = ctk.Frame(self.sidebar_frame, height=1, bg="#333333")
            f.pack(fill="x", pady=6)

        # Title
        _lbl(self.sidebar_frame, "🧬 GA Dashboard", font=title_font).pack(
            anchor="w", pady=(0, 8)
        )

        _sep()

        self.lbl_gen   = _lbl(self.sidebar_frame, "Generations : —")
        self.lbl_best  = _lbl(self.sidebar_frame, "Best fitness : —")
        self.lbl_avg   = _lbl(self.sidebar_frame, "Avg fitness  : —")
        self.lbl_valid = _lbl(self.sidebar_frame, "Valid indivs : —")
        for w in (self.lbl_gen, self.lbl_best, self.lbl_avg, self.lbl_valid):
            w.pack(anchor="w", pady=1)

        _sep()

        _lbl(self.sidebar_frame, "Best fitness progress:").pack(anchor="w", pady=(0, 4))
        if USE_CTK:
            self.progress_bar = ctk.CTkProgressBar(
                self.sidebar_frame, width=200, height=16,
                progress_color=COLOR_GREEN, fg_color="#2a2a2a",
            )
            self.progress_bar.set(0)
        else:
            self.progress_bar = None
        if self.progress_bar:
            self.progress_bar.pack(anchor="w", pady=(0, 2))
        self.lbl_progress_val = _lbl(self.sidebar_frame, "0", font=("Segoe UI", 9))
        self.lbl_progress_val.pack(anchor="w")

        _sep()

        if USE_CTK:
            btn_frame = ctk.CTkFrame(self.sidebar_frame, fg_color=COLOR_BG)
        else:
            btn_frame = ctk.Frame(self.sidebar_frame, bg=COLOR_BG)
        btn_frame.pack(fill="x", pady=(4, 0))

        def _btn(text, cmd):
            if USE_CTK:
                return ctk.CTkButton(btn_frame, text=text, command=cmd)
            return ctk.Button(btn_frame, text=text, command=cmd,
                              bg="#2d2d2d", fg=COLOR_TEXT, relief="raised")

        self.random_btn = _btn("Random Game", self.on_random_game)
        self.step_btn   = _btn("Step",        self.on_step_clicked)
        self.reset_btn  = _btn("Reset",       self.on_reset)

        for col, btn in enumerate((self.random_btn, self.step_btn, self.reset_btn)):
            btn.grid(row=0, column=col, padx=2, pady=2, sticky="ew")
            btn_frame.grid_columnconfigure(col, weight=1)

    def _center_window(self) -> None:
        self.root.update_idletasks()
        w, h = self.root.winfo_width(), self.root.winfo_height()
        x = (self.root.winfo_screenwidth()  // 2) - (w // 2)
        y = (self.root.winfo_screenheight() // 2) - (h // 2)
        self.root.geometry(f"+{x}+{y}")

    def _load_target_pool(self) -> List[str]:
        """Load valid, non-degenerate equations to use as hidden targets (simulation only)."""
        def _is_degenerate(eq: str) -> bool:
            if eq.endswith("=0"):
                return True
            lhs = eq.split("=")[0]
            return "0*" in lhs or "*0" in lhs or lhs.startswith("0/")

        dataset_path = Path(__file__).parent / "valid_nerdle_equations.txt"
        if dataset_path.exists():
            eqs = [
                line.strip()
                for line in dataset_path.read_text(encoding="utf-8").splitlines()
                if len(line.strip()) == EQ_LENGTH and not _is_degenerate(line.strip())
            ]
            if eqs:
                return eqs
        all_eqs = generate_all_equations(max_term=50, include_three_terms=True)
        return [e for e in all_eqs if not _is_degenerate(e)]

    def _set_cell(self, row: int, col: int, char: str, color: str) -> None:
        w = self.grid_cells[row][col]
        if USE_CTK:
            w.configure(text=char, fg_color=color)
        else:
            w.configure(text=char, bg=color)

    def _clear_grid(self) -> None:
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                w = self.grid_cells[r][c]
                if USE_CTK:
                    w.configure(text="", fg_color=COLOR_GRID_BG)
                else:
                    w.configure(text="", bg=COLOR_GRID_BG)

    def _set_step_state(self, enabled: bool) -> None:
        self.step_btn.configure(state="normal" if enabled else "disabled")

    def _update_dashboard(self) -> None:
        """Refresh sidebar labels from self.last_ga_stats."""
        st = self.last_ga_stats
        if not st:
            return
        self.lbl_gen.configure(
            text=f"Generations : {st.get('generations', '—')}"
        )
        self.lbl_best.configure(
            text=f"Best fitness : {st.get('best_fitness', 0):.1f}"
        )
        self.lbl_avg.configure(
            text=f"Avg fitness  : {st.get('avg_fitness', 0):.1f}"
        )
        self.lbl_valid.configure(
            text=f"Valid indivs : {st.get('valid_pct', 0):.1%}"
        )
        best = st.get('best_fitness', 0)
        MAX_FITNESS = 128.0
        if self.progress_bar:
            self.progress_bar.set(min(best / MAX_FITNESS, 1.0))
        self.lbl_progress_val.configure(text=f"{best:.0f}")



    def on_random_game(self) -> None:
        self.solver.reset()
        self._clear_grid()
        self.current_row = 0
        self.target = random.choice(self._target_pool)
        self.last_ga_stats = {}
        for lbl in (self.lbl_gen, self.lbl_best, self.lbl_avg, self.lbl_valid):
            lbl.configure(text=lbl.cget("text").split(":")[0] + " : —")
        if self.progress_bar:
            self.progress_bar.set(0)
        self.lbl_progress_val.configure(text="0")
        self._set_step_state(True)

    def on_reset(self) -> None:
        self.solver.reset()
        self._clear_grid()
        self.current_row = 0
        self.target = None
        self.last_ga_stats = {}
        for lbl in (self.lbl_gen, self.lbl_best, self.lbl_avg, self.lbl_valid):
            lbl.configure(text=lbl.cget("text").split(":")[0] + " : —")
        if self.progress_bar:
            self.progress_bar.set(0)
        self.lbl_progress_val.configure(text="0")
        self._set_step_state(False)

    def on_step_clicked(self) -> None:
        if self.is_busy:
            return
        if self.target is None:
            self.on_random_game()
        if self.current_row >= GRID_ROWS:
            return

        self.is_busy = True
        self._set_step_state(False)
        threading.Thread(target=self._compute_ga_step, daemon=True).start()

    def _compute_ga_step(self) -> None:
        """Run one GA guess in a background thread; schedule UI update."""
        target = self.target
        if target is None:
            self.root.after(0, self._on_step_finished, None, None)
            return

        guess   = self.solver.choose_next_guess(self.current_row)
        pattern = feedback_pattern(guess, target)
        self.solver.apply_feedback(guess, pattern)
        self.last_ga_stats = dict(self.solver.last_stats)

        self.root.after(0, self._on_step_finished, guess, pattern)

    def _on_step_finished(
        self,
        guess: Optional[str],
        pattern: Optional[str],
    ) -> None:
        self.is_busy = False

        if guess is None or pattern is None:
            self._set_step_state(True)
            return

        for col, ch in enumerate(guess):
            color = (
                COLOR_GREEN  if pattern[col] == "G" else
                COLOR_PURPLE if pattern[col] == "P" else
                COLOR_GRAY
            )
            self._set_cell(self.current_row, col, ch, color)

        self.current_row += 1
        self._update_dashboard()

        finished = (guess == self.target) or (self.current_row >= GRID_ROWS)
        if finished:
            self._set_step_state(False)
            if not USE_CTK:
                msg = (
                    f"Solved! Target: {self.target}"
                    if guess == self.target
                    else f"Out of guesses. Target was: {self.target}"
                )
                try:
                    messagebox.showinfo("Game Over", msg)  # type: ignore
                except Exception:
                    print(msg)
        else:
            self._set_step_state(True)

    def run(self) -> None:
        self.on_reset()
        self.root.mainloop()


if __name__ == "__main__":
    gui = NerdleGUI()
    gui.run()
