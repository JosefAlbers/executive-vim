# {{{utils
# Copyright 2026 J Joe
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#    http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from dataclasses import dataclass
from typing import Any, Callable, Optional
from enum import Enum, auto
import random

import numpy as np
import pandas as pd
from scipy.stats import qmc
from scipy import stats
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


def _make_rng(seed, rng):
    """Return rng if provided, otherwise construct a new random.Random from seed."""
    return rng if rng is not None else random.Random(seed)


def minimum_n(base_accuracy=0.5, effect_size=0.1, alpha=0.05, power=0.8,
              n_features=5, n_sim=500, seed=42):
    """Estimate minimum sample size to achieve target statistical power via simulation."""
    rng = np.random.default_rng(seed)

    for N in range(20, 2001, 10):
        detections = 0
        for _ in range(n_sim):
            # Simulate LHS-like orthogonal X (standardized)
            X_sim    = rng.standard_normal((N, n_features))
            log_odds = stats.logistic.ppf(base_accuracy) + effect_size * X_sim[:, 0]
            y_sim    = (rng.uniform(size=N) < 1 / (1 + np.exp(-log_odds))).astype(int)
            if len(np.unique(y_sim)) < 2:
                continue
            try:
                res = sm.Logit(y_sim, sm.add_constant(X_sim)).fit(disp=False)
                if res.pvalues[1] < alpha:   # pvalue for the first feature
                    detections += 1
            except Exception:
                continue
        achieved_power = detections / n_sim
        if achieved_power >= power:
            print(f"Minimum N = {N}  (achieved power = {achieved_power:.2f} "
                  f"at effect_size={effect_size}, alpha={alpha}, "
                  f"base_accuracy={base_accuracy})")
            return N

    print(f"Power {power} not achieved within N=2000 — try larger effect_size or relax alpha")
    return None


def random_pos(row_max, col_max, rng):
    """Return a random (row, col) within the given bounds."""
    return rng.randrange(row_max), rng.randrange(col_max)


def freeze(x):
    """Recursively convert lists to tuples for hashability."""
    if isinstance(x, list):
        return tuple(freeze(i) for i in x)
    return x


def pepper_into_raw(raw, pepper, rng):
    """Insert pepper items at random positions within raw, returning a new list."""
    result = list(raw)
    for p in list(pepper):
        i = rng.randrange(len(result) + 1)
        result.insert(i, p)
    return result
# }}}utils
# {{{vim
class CellKind(Enum):
    WORD  = auto()
    SPACE = auto()

    @classmethod
    def of(cls, ch: str) -> "CellKind":
        return cls.WORD if ch == "#" else cls.SPACE

    def is_word(self)  -> bool: return self is CellKind.WORD
    def is_blank(self) -> bool: return self is CellKind.SPACE


def make_grid(height: int, width: int, word_density: float = 0.45, seed=None, rng=None) -> list[list[str]]:
    """Generate a random character grid of # (word) and space cells."""
    rng = _make_rng(seed, rng)
    grid = []
    for _ in range(height):
        row = []
        while len(row) < width:
            remaining = width - len(row)
            if rng.random() < word_density and remaining >= 2:
                wlen = rng.randint(2, min(6, remaining))
                row.extend(["#"] * wlen)
            else:
                glen = rng.randint(1, min(3, remaining))
                row.extend([" "] * glen)
        grid.append(row[:width])
    return grid


class Vim:
    """Minimal Vim-like cursor on a character grid, supporting motion and edit commands."""

    def __init__(self, size=(20, 40), pos=(0, 0), grid=None, seed=None):
        """Initialize the grid, cursor position, command state, and key vocabulary."""
        raw   = grid if grid is not None else make_grid(*size, seed=seed)
        rows  = [list(row) for row in raw]
        max_w = max((len(r) for r in rows), default=0)
        self.grids  = [[r + [" "] * (max_w - len(r)) for r in rows]]
        self.height = len(self.grids[0])
        self.width  = len(self.grids[0][0]) if self.grids[0] else 0
        self.pos    = self._clamp(pos)
        self.state  = [{"key": None, "pos": self.pos, "n_grid": 1}]
        self.key_buffer = ""
        self.vocab  = self._build_vocab()

    def _build_vocab(self):
        """Map key strings to their handler methods."""
        return {
            "h":  self._h,  "l":  self._l,
            "j":  self._j,  "k":  self._k,
            "0":  self._0,  "$":  self._dollar,
            "^":  self._caret,
            "w":  self._w,  "b":  self._b,  "e":  self._e,
            "G":  self._G,  "gg": self._gg,
            # edits
            "dd": self._dd, "D":  self._D,  "dw": self._dw,
            # undo
            "u":  self._u,
        }

    @property
    def grid(self):
        """The current (most recent) grid state."""
        return self.grids[-1]

    def __call__(self, keys: str) -> None:
        """Feed a string of key characters into the command buffer."""
        for ch in keys:
            self.key_buffer += ch
            self._try_flush()

    def _try_flush(self) -> None:
        """Parse and dispatch the pending key buffer, handling count prefixes."""
        buf = self.key_buffer
        i = 0
        while i < len(buf) and buf[i].isdigit() and not (buf[i] == "0" and i == 0):
            i += 1
        count_str = buf[:i]
        key_part  = buf[i:]

        if not key_part:
            return

        for length in range(len(key_part), 0, -1):
            key = key_part[:length]
            if key in self.vocab:
                count = int(count_str) if count_str else 1
                self.vocab[key](count)
                self.key_buffer = key_part[length:]
                if self.key_buffer:
                    self._try_flush()
                return
            if any(k.startswith(key) for k in self.vocab):
                return  # partial match — wait for more input

        self._append_state(count_str + key_part[0])
        self.key_buffer = key_part[1:]
        if self.key_buffer:
            self._try_flush()

    def _append_state(self, key: str) -> None:
        """Record the current key, cursor position, and grid version to the state log."""
        self.state.append({"key": key, "pos": self.pos, "n_grid": len(self.grids)})

    def render(self, add_cursor=True, goal=None):
        """Return the grid as a string, optionally marking the cursor and a goal cell."""
        lines = []
        for r, row in enumerate(self.grid):
            line = ""
            for c, cell in enumerate(row):
                if add_cursor and (r, c) == self.pos:
                    line += "█"
                elif goal and (r, c) == goal:
                    line += "X"
                else:
                    line += cell
            lines.append(line)
        return "\n".join(lines)

    def render_boxed(self, add_cursor=True, goal=None):
        """Return the rendered grid surrounded by a Unicode box border."""
        lines = self.render(add_cursor, goal).splitlines()
        w = max(len(l) for l in lines)
        return "\n".join([
            "┌" + "─" * w + "┐",
            *("│" + l.ljust(w) + "│" for l in lines),
            "└" + "─" * w + "┘",
        ])

    def _clamp(self, pos):
        """Clamp (row, col) to valid grid bounds."""
        r, c = pos
        return (max(0, min(self.height - 1, r)), max(0, min(self.width - 1, c)))

    def _kind(self, r, c):
        """Return the CellKind at (r, c), defaulting to SPACE if out of bounds."""
        if 0 <= r < self.height and 0 <= c < self.width:
            return CellKind.of(self.grid[r][c])
        return CellKind.SPACE

    def _linear(self, r, c):  return r * self.width + c
    def _at(self, idx):       return divmod(max(0, min(self.height * self.width - 1, idx)), self.width)
    def _kind_at(self, idx):  return self._kind(*self._at(idx))

    def _move(self, n, dr, dc, label):
        """Move cursor by (dr*n, dc*n), clamp, and record state."""
        r, c = self.pos
        self.pos = self._clamp((r + dr * n, c + dc * n))
        self._append_state(label if n == 1 else f"{n}{label}")

    def _h(self, n): self._move(n,  0, -1, "h")
    def _l(self, n): self._move(n,  0, +1, "l")
    def _j(self, n): self._move(n, +1,  0, "j")
    def _k(self, n): self._move(n, -1,  0, "k")

    def _0(self, n):
        """Move to column 0."""
        self.pos = (self.pos[0], 0)
        self._append_state("0")

    def _dollar(self, n):
        """Move to the last column."""
        self.pos = (self.pos[0], self.width - 1)
        self._append_state("$")

    def _caret(self, n):
        """Move to the first word character in the current row."""
        r = self.pos[0]
        for c in range(self.width):
            if self._kind(r, c).is_word():
                self.pos = (r, c)
                self._append_state("^")
                return
        self.pos = (r, 0)
        self._append_state("^")

    def _G(self, n):
        """Move to the last row (or row n-1 if a count is given)."""
        target = (n - 1) if n > 1 else (self.height - 1)
        self.pos = self._clamp((target, self.pos[1]))
        self._append_state(f"{'G' if n==1 else f'{n}G'}")

    def _gg(self, n):
        """Move to the first row."""
        self.pos = (0, self.pos[1])
        self._append_state("gg")

    def _w_pos(self, n):
        """Return the cursor position after n forward word jumps, without mutating state."""
        r, c = self.pos
        for _ in range(n):
            while c < self.width and self._kind(r, c).is_word():
                c += 1
            while c < self.width and self._kind(r, c).is_blank():
                c += 1
            if c >= self.width:
                r += 1
                c = 0
                while r < self.height:
                    while c < self.width and self._kind(r, c).is_blank():
                        c += 1
                    if c < self.width:
                        break
                    r += 1
                    c = 0
        return self._clamp((r, c))

    def _w(self, n):
        """Move forward to the start of the next word."""
        self.pos = self._w_pos(n)
        self._append_state(f"{'w' if n==1 else f'{n}w'}")

    def _b(self, n):
        """Move backward to the start of the previous word."""
        idx = self._linear(*self.pos)
        for _ in range(n):
            idx -= 1
            if idx <= 0: idx = 0; break
            while idx > 0 and self._kind_at(idx).is_blank():    idx -= 1
            while idx > 0 and self._kind_at(idx - 1).is_word(): idx -= 1
        self.pos = self._clamp(self._at(max(0, idx)))
        self._append_state(f"{'b' if n==1 else f'{n}b'}")

    def _e(self, n):
        """Move forward to the end of the next word."""
        limit = self.height * self.width
        idx   = self._linear(*self.pos)
        for _ in range(n):
            idx += 1
            if idx >= limit: break
            while idx < limit     and self._kind_at(idx).is_blank():      idx += 1
            while idx + 1 < limit and self._kind_at(idx + 1).is_word():   idx += 1
        self.pos = self._clamp(self._at(min(idx, limit - 1)))
        self._append_state(f"{'e' if n==1 else f'{n}e'}")

    def _dd(self, n):
        """Replace n rows starting at the cursor with spaces."""
        new_grid = [list(r) for r in self.grid]
        r, _ = self.pos
        for i in range(n):
            if r + i < self.height:
                new_grid[r + i] = [" "] * self.width
        self.grids.append(new_grid)
        self.pos = self._clamp((r, 0))
        self._append_state(f"{'dd' if n==1 else f'{n}dd'}")

    def _D(self, n):
        """Replace from the cursor to the end of the row with spaces."""
        new_grid = [list(r) for r in self.grid]
        r, c = self.pos
        for col in range(c, self.width):
            new_grid[r][col] = " "
        self.grids.append(new_grid)
        self.pos = (r, max(0, c - 1))
        self._append_state("D")

    def _dw(self, n):
        """Replace from the cursor up to the start of the next word with spaces."""
        new_grid = [list(r) for r in self.grid]
        r, c     = self.pos
        end_idx  = self._linear(*self._w_pos(n))
        for idx in range(self._linear(r, c), end_idx):
            tr, tc = self._at(idx)
            new_grid[tr][tc] = " "
        self.grids.append(new_grid)
        self.pos = (r, max(0, c - 1))
        self._append_state(f"{'dw' if n==1 else f'{n}dw'}")

    def _u(self, n):
        """Undo the last edit by reverting to the previous grid and cursor state."""
        target_n = len(self.grids) - 1
        for i in range(len(self.state) - 1, -1, -1):
            if self.state[i]["n_grid"] == target_n:
                self.grids = self.grids[:target_n]
                self.pos   = self.state[i]["pos"]
                del self.state[i + 1:]
                self._append_state("u")
                return
        self._append_state("u")


def cli(vim=None):
    """Interactive REPL for manually exercising Vim commands."""
    if vim is None:
        vim = Vim(grid=['###  #', '#  ## ', '## # #'])
    print(f"{vim.state=}")
    print(vim.render_boxed())

    while True:
        try:
            cmd = input("vim> ")
            if cmd in {"q", "quit", "exit"}:
                break
            vim(cmd)
            print(f"{vim.state=}")
            print(vim.render_boxed())
        except (EOFError, KeyboardInterrupt):
            break
# }}}vim
# {{{prompt
def make_key_sequence(
    length: int,
    keys: list[str] = None,
    count_keys: list[str] = None,
    max_count: int = 9,
    count_prob: float = 0.3,
    seed=None,
    rng=None,
) -> list[str]:
    """Generate a random list of Vim key tokens, optionally prefixed with repeat counts."""
    if keys is None:
        keys = ["h", "l", "j", "k", "0", "$", "^", "w", "b", "e", "G", "gg", "dd", "D", "dw", "u"]
    if count_keys is None:
        count_keys = {"h", "l", "j", "k", "w", "b", "e"}

    rng = _make_rng(seed, rng)
    tokens = []
    for _ in range(length):
        key = rng.choice(keys)
        if key in count_keys and rng.random() < count_prob:
            count = rng.randint(2, max_count)
            tokens.append(f"{count}{key}")
        else:
            tokens.append(key)
    return tokens

def trace(keys: list[str]=None, pos=None, grid=None, draw=False, for_test=False) -> dict[str, str]:
    """Simulate key(s) from a position and return rendered before/after states."""
    if grid is None:
        grid = ['###  #', '#  ## ', ' # # #']
    if pos is None:
        pos = (1, 3)
    if keys is None:
        v = Vim(grid=grid, pos=pos)
        return v.render_boxed(add_cursor=False)
    res = {}
    for key in keys:
        v = Vim(grid=grid, pos=pos)
        if draw:
            before = v.render_boxed()
            v(key)
            after = v.render_boxed()
            end   = v.pos
            if for_test:
                r = (f"{pos}\n{before}\n+ {for_test} ->", end, after)
            else:
                r = f"{pos}\n{before}\n+ {key} -> {end}\n{after}"
        else:
            v(key)
            end = v.pos
            if for_test:
                r = (f"{pos} + {for_test} ->", end, '')
            else:
                r = f"{pos} + {key} -> {end}"
        res[key] = r
    return res


def make_prompt(
        h_size = 50,
        w_size = 80,
        d_size = 0.45,
        n_combo = 30,
        n_pepper = 1,
        max_count = 9,
        count_prob = 0.3,
        max_attempt=10,
        seed = 86,
        rng = None,
        no_op_keys=None, rules=None, draw=True, edit=True):
    """Build a full LLM evaluation prompt: rules, few-shot examples, and a test case."""
    if rng is None:
        rng = random.Random(seed)
    dict_rules = {
        "h": "h moves the cursor left by 1",
        "j": "j moves the cursor down by 1",
        "k": "k moves the cursor up by 1",
        "l": "l moves the cursor right by 1",

        "w": "w moves to the start of the next word",
        "b": "b moves to the start of the previous word",
        "e": "e moves to the end of the next word",

        "0": "0 moves to the first column of the row",
        "^": "^ moves to the first word character in the row",
        "$": "$ moves to the last column of the row",

        "G": "G moves to the last row",
        "gg": "gg moves to the first row",

        "D": "D replaces everything from the cursor to the end of the row with spaces",
        "dd": "dd replaces entire rows starting at the cursor with spaces",
        "dw": "dw replaces from the cursor up to the start of the next word with spaces",
        "u": "u undoes the last edit (restores the previous grid and cursor position)",

    }
    dict_nshot = {}
    grid_nshot = ['###  #', '#  ## ', ' # # #']
    keys = ["l","w","e"]
    dict_nshot |= trace(keys, pos=(0,5), grid=grid_nshot, draw=draw)
    keys = ["b","h"]
    dict_nshot |= trace(keys, pos=(1,0), grid=grid_nshot, draw=draw)
    keys = ["0","^"]
    dict_nshot |= trace(keys, pos=(2,4), grid=grid_nshot, draw=draw)
    keys = ["$","G","gg","dd","dw","Du"]
    dict_nshot |= trace(keys, pos=(1,3), grid=grid_nshot, draw=draw)
    dict_nshot['u'] = dict_nshot.pop('Du')
    if no_op_keys is not None:
        dict_rules = {k: v for k, v in dict_rules.items() if k not in no_op_keys}
        dict_nshot = {k: v for k, v in dict_nshot.items() if k not in no_op_keys}
    if rules is None:
        rules_block = list(dict_rules.values())
    else:
        rules_block = [dict_rules[k] for k in rules]
    rules_block = rng.sample(rules_block, k=len(rules_block))
    rules_block = '\n'.join(rules_block)
    nshot_block = list(dict_nshot.values())
    nshot_block = rng.sample(nshot_block, k=len(nshot_block))
    if draw:
        nshot_block = [f'Example Cursor {i}:\n{b}' for i, b in enumerate(nshot_block)]
    nshot_block = f'Example Grid:\n{trace(keys=None, pos=None, grid=grid_nshot)}\n' + '\n'.join(nshot_block)

    for _ in range(max_attempt):
        c_test = random_pos(h_size, w_size, rng=rng)
        g_test = make_grid(height=h_size, width=w_size, word_density=d_size, rng=rng)
        rendered_e_test = trace(keys=None, pos=None, grid=g_test, draw=draw)
        _edit_keys = {'dd', 'dw', 'D', 'u'}
        _k_test_keys = list(dict_rules.keys() | dict_nshot.keys())
        if not edit:
            _k_test_keys = [k for k in _k_test_keys if k not in _edit_keys]
        k_test = make_key_sequence(length=n_combo, keys=_k_test_keys, count_keys=None, max_count=max_count, count_prob=count_prob, rng=rng)
        if no_op_keys is None:
            p_test = k_test
            break
        else:
            p_test = pepper_into_raw(k_test, no_op_keys*n_pepper, rng=rng)
            v = Vim(grid=g_test, pos=c_test)
            v(''.join(k_test))
            _k_res = v.pos
            v = Vim(grid=g_test, pos=c_test)
            v(''.join(p_test))
            _p_res = v.pos
            if _k_res != _p_res:
                break

    q_test, a_test, _ = list(trace([''.join(k_test)], pos=c_test, grid=g_test, draw=draw, for_test = ''.join(p_test)).values())[0]
    test = f'Test Grid:\n{rendered_e_test}\nTest Cursor:\n{q_test}'
    prompt = f"""You are executing cursor movements on a grid.
Any key not listed below does nothing.
{rules_block}
A number before a key repeats it (e.g. 3j = jjj)
Apply keys from left to right.
Update the cursor after each step.
Return ONLY the final position in format: (row,col)

{nshot_block}

{test}
""".strip()
    return dict(prompt=prompt, g_test=g_test, c_test=c_test, q_test=q_test, answer=a_test, k_test=k_test, p_test=p_test)
# }}}prompt
# {{{sample
def lhs_sample(N, param_ranges, seed):
    """Draw N Latin Hypercube samples scaled to param_ranges."""
    sampler = qmc.LatinHypercube(d=len(param_ranges), seed=seed)
    scaled  = qmc.scale(sampler.random(n=N),
                        [r[1] for r in param_ranges],
                        [r[2] for r in param_ranges])
    return [
        {name: (int(v) if dtype is int else float(v))
         for v, (name, _, _, dtype) in zip(row, param_ranges)}
        for row in scaled
    ]


def jitter(val, low, high, dtype, rng, scale=0.05):
    """Perturb val by a small random amount within [low, high], preserving dtype."""
    span = (high - low) * scale
    return dtype(float(np.clip(val + rng.uniform(-span, span), low, high)))


def sample_no_op_keys(rng, no_op_keys_pool, none_prob=0.5, max_no_op_keys=3):
    """50% chance of None, otherwise a random 1–min(3, pool_size) subset."""
    if rng.random() < none_prob:
        return None
    k = rng.randint(1, min(max_no_op_keys, len(no_op_keys_pool)))
    return sorted(rng.sample(no_op_keys_pool, k))


def _try_build_row(params, param_ranges, no_op_keys, no_op_keys_pool, draw, rules, rng_main, np_rng,
                   seen_params, seen_outputs, edit=True):
    """Attempt to build one deduplicated evaluation row, jittering params on retries.

    Returns the completed row dict on success, or None if all attempts are exhausted.
    """
    for attempt in range(10):
        if attempt > 0:
            params = {
                name: jitter(params[name], lo, hi, dt, np_rng)
                for name, lo, hi, dt in param_ranges
            }

        param_key = tuple(params.values())
        if param_key in seen_params:
            continue

        exc         = sample_no_op_keys(rng_main, no_op_keys_pool) if no_op_keys == "sample" else no_op_keys
        _draw       = rng_main.choice([True, False]) if draw       is None else draw
        _allow_edit = rng_main.choice([True, False]) if edit is None else edit
        n_combo = params["n_combo"]
        kwargs  = dict(
            **params,
            n_pepper  = rng_main.randint(0, min(3, max(1, int(n_combo * 0.2)))),
            max_count = 9, count_prob = 0.3, max_attempt = 10,
            rules=rules, no_op_keys=exc, draw=_draw, edit=_allow_edit,
        )
        rng_call = random.Random(rng_main.randint(0, 10**9))
        out      = make_prompt(**kwargs, rng=rng_call)
        row      = {**kwargs, **out}

        output_key = (freeze(row["g_test"]), row["c_test"], freeze(row["p_test"]))
        if output_key in seen_outputs:
            continue

        seen_params.add(param_key)
        seen_outputs.add(output_key)
        return row, exc, _draw, _allow_edit

    return None


def build(N=9, seed=86, no_op_keys=None, no_op_keys_pool=None, draw=None, rules=None, param_ranges=None, edit=True):
    """Generate N evaluation rows as two DataFrames: one for KG, one with full metadata."""
    if param_ranges is None:
        param_ranges = [
            ("h_size",  5,   120, int),
            ("w_size",  3,   120, int),
            ("n_combo", 1,   100, int),
            ("d_size",  0.3, 0.6, float),
        ]
    if no_op_keys_pool is None:
        no_op_keys_pool = ["j", "k", "e"]

    rng_main = random.Random(seed)
    np_rng   = np.random.default_rng(seed)

    samples    = lhs_sample(N, param_ranges, seed)
    samples[0] = {name: lo for name, lo, _, _ in param_ranges}  # baseline: easiest first

    rows         = []
    seen_params  = set()
    seen_outputs = set()

    for sample in samples:
        result = _try_build_row(
            dict(sample), param_ranges, no_op_keys, no_op_keys_pool, draw, rules,
            rng_main, np_rng, seen_params, seen_outputs, edit=edit,
        )
        if result is None:
            print(f"Warning: dropped {sample} after 10 retries")
            continue

        row, exc, _draw, _allow_edit = result
        row["n_noops"] = len(row["p_test"]) - len(row["k_test"])
        row["draw"]             = int(_draw)       # store as 0/1 for regression
        row["edit"]             = int(_allow_edit) # store as 0/1 for regression
        row["problem_id"]       = f'{len(rows)}_{_draw}_{exc}_{rules}_{seed}_{N}'
        rows.append(row)

    for_kg = [{"prompt": r["prompt"], "answer": r["answer"], "problem_id": r["problem_id"]} for r in rows]
    return pd.DataFrame(for_kg), pd.DataFrame(rows)
# }}}sample
# {{{analyze
def _acc_cell(df, is_correct_col="is_correct"):
    """Return 'correct/total (pct)' string, or '-' if empty."""
    n = len(df)
    if n == 0:
        return "-"
    c = int(df[is_correct_col].sum())
    return f"{c}/{n} ({c/n:.2f})"


def print_analysis(enriched: pd.DataFrame) -> None:
    """Print per-row tables and accuracy breakdowns; does not modify enriched."""
    stat_cols = ["problem_id", "h_size", "w_size", "n_combo",
                 "n_noops", "model_response", "answer"]
    present_cols = [c for c in stat_cols if c in enriched.columns]

    correct   = enriched[enriched["is_correct"] == True]
    incorrect = enriched[enriched["is_correct"] == False]
    print("# CORRECT"); print(correct[present_cols].to_string(index=False))
    print("# WRONG"); print(incorrect[present_cols].to_string(index=False))

    total = len(enriched)
    print(f"\n# Accuracy: {len(correct)}/{total} ({len(correct)/total:.3f})\n")

    # Features of interest, in display order
    feature_cols = ["h_size", "w_size", "n_combo", "n_noops", "draw", "edit"]
    feature_cols = [c for c in feature_cols if c in enriched.columns]

    # Partition by number of unique values; drop constants
    binary   = [(c, sorted(enriched[c].unique())) for c in feature_cols
                if enriched[c].nunique() == 2]
    multi    = [c for c in feature_cols if enriched[c].nunique() > 2]

    # --- marginal accuracy for each binary feature ---
    col_w = 20
    for col, vals in binary:
        print(f"# Accuracy by {col}")
        for v in vals:
            label = f"{col}={v}"
            print(f"  {label:<{col_w}}: {_acc_cell(enriched[enriched[col] == v])}")

    # --- 2x2 tables for every pair of binary features ---
    if len(binary) >= 2:
        pairs = [(binary[i], binary[j])
                 for i in range(len(binary)) for j in range(i + 1, len(binary))]
        cell_w = 18
        for (col_a, vals_a), (col_b, vals_b) in pairs:
            print(f"\n# Accuracy table ({col_a} x {col_b})")
            header = f"{'':>{col_w}} | " + "  ".join(f"{col_b}={v!s:<{cell_w}}" for v in vals_b)
            print(header)
            print("  " + "-" * (len(header) - 2))
            for va in vals_a:
                row_str = f"{f'{col_a}={va!s}':>{col_w}} | "
                for vb in vals_b:
                    cell = _acc_cell(enriched[(enriched[col_a] == va) & (enriched[col_b] == vb)])
                    row_str += f"{cell:<{cell_w}}  "
                print(row_str)

    # --- pass multi-valued features to regression/stats ---
    try:
        analyze(enriched, feature_cols=multi if multi else None)
    except Exception as e:
        print(e)



def analyze(enriched: pd.DataFrame, feature_cols=None, n_bootstrap=1000):
    """Fit logistic regression on difficulty features, print coefficients/CIs, and plot marginals."""
    if feature_cols is None:
        feature_cols = ["h_size", "w_size", "n_combo"]

    # keep only non-constant columns
    feature_cols = [c for c in feature_cols if c in enriched.columns and enriched[c].nunique() > 1]

    # --- keep pandas (important for statsmodels consistency)
    X_df = enriched[feature_cols].copy()
    y    = enriched["is_correct"].astype(int)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_df)
    X_scaled_df = pd.DataFrame(X_scaled, columns=feature_cols, index=X_df.index)

    # --- statsmodels (for coef, p-values, CI)
    X_sm = sm.add_constant(X_scaled_df, has_constant="add")

    sm_ok = True
    try:
        result = sm.Logit(y, X_sm).fit(disp=False)

        params = result.params.drop("const", errors="ignore")
        pvals  = result.pvalues.drop("const", errors="ignore")
        ci     = result.conf_int().drop(index="const", errors="ignore")

    except Exception as e:
        print(f"[statsmodels failed: {e}]")
        sm_ok = False
        params = pd.Series(index=feature_cols, dtype=float)
        pvals  = pd.Series(index=feature_cols, dtype=float)
        ci     = pd.DataFrame(index=feature_cols, columns=[0, 1], dtype=float)

    # --- sklearn (for predictions / margins)
    clf = LogisticRegression(max_iter=500)
    clf.fit(X_scaled, y)

    print("\n# Logistic Regression Coefficients (standardized)")
    print(f"  {'feature':>18}  {'coef':>7}  {'p':>6}  {'95% CI (asymptotic)':>20}  note")
    print("  " + "-" * 70)

    for name in feature_cols:
        coef = params.get(name, np.nan)
        direction = "harder" if coef < 0 else "easier"

        if sm_ok and name in pvals.index:
            p = pvals[name]
            lo, hi = ci.loc[name]
            sig    = "*" if p < 0.05 else ("~" if p < 0.1 else " ")
            p_str  = f"{p:.3f}{sig}"
            ci_str = f"[{lo:+.2f}, {hi:+.2f}]"
        else:
            p_str = ci_str = "n/a"

        print(f"  {name:>18}  {coef:>+7.3f}  {p_str:>6}  {ci_str:>20}  ({direction} as it grows)")

    if sm_ok:
        print("  (* p<0.05, ~ p<0.1 -- treat with caution at small N)")

    # --- bootstrap (more reliable at small N)
    rng_b      = np.random.default_rng(42)
    boot_coefs = []

    for _ in range(n_bootstrap):
        idx = rng_b.choice(len(y), size=len(y), replace=True)

        if len(np.unique(y.iloc[idx])) < 2:
            continue

        X_b = X_scaled[idx]
        y_b = y.iloc[idx]

        clf_b = LogisticRegression(max_iter=500)
        clf_b.fit(X_b, y_b)
        boot_coefs.append(clf_b.coef_[0])

    if boot_coefs:
        boot_coefs = np.array(boot_coefs)
        lo_b = np.percentile(boot_coefs, 2.5,  axis=0)
        hi_b = np.percentile(boot_coefs, 97.5, axis=0)

        print("\n  Bootstrap 95% CIs (percentile method):")
        for name, lo, hi in zip(feature_cols, lo_b, hi_b):
            sig = " *" if lo * hi > 0 else ""
            print(f"  {name:>18}  [{lo:+.3f}, {hi:+.3f}]{sig}")

    # --- difficulty score
    enriched = enriched.copy()
    enriched["difficulty"] = -clf.decision_function(X_scaled)

    print("\n# Problems by difficulty")
    disp_cols = ["problem_id"] + feature_cols + ["difficulty", "is_correct"]
    print(enriched.sort_values("difficulty")[disp_cols].to_string(index=False))

    # --- marginal plots
    medians   = np.median(X_scaled, axis=0)
    fig, axes = plt.subplots(1, len(feature_cols), figsize=(4 * len(feature_cols), 4))

    if len(feature_cols) == 1:
        axes = [axes]

    for ax, i, name in zip(axes, range(len(feature_cols)), feature_cols):
        sweep = np.tile(medians, (100, 1))
        sweep[:, i] = np.linspace(X_scaled[:, i].min(), X_scaled[:, i].max(), 100)

        probs = clf.predict_proba(sweep)[:, 1]

        ax.plot(sweep[:, i], probs)
        ax.scatter(X_scaled[:, i], y, alpha=0.5, zorder=5)

        ax.set_xlabel(name)
        ax.set_ylabel("P(correct)")
        ax.set_title(f"Marginal: {name}")
        ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig("marginal_effects.png", dpi=150)
    plt.show()

    return enriched
# }}}analyze
# {{{KG
#!pip install scipy scikit-learn matplotlib statsmodels
import kaggle_benchmarks as kbench

@dataclass
class Prediction:
    row: int
    col: int

@kbench.task(name="Exec_Vim")
def single_task(llm, prompt: str, answer: tuple[int, int], problem_id: str) -> dict:
    """Run a single prompt through the LLM and check whether the predicted position is correct."""
    try:
        response   = llm.prompt(prompt, schema=Prediction)
        pred       = (response.row, response.col)
        is_correct = pred == answer
        kbench.assertions.assert_true(is_correct, expectation=f"Expected {answer}, got {pred}.")
        return {"is_correct": is_correct, "model_response": str(response)}
    except Exception as e:
        return {"is_correct": False, "model_response": str(e)}

@kbench.task(name="Exec_Vim_Batch")
def batch_task(llm, evaluation_data: pd.DataFrame, full_data: pd.DataFrame) -> float:
    """Evaluate the LLM on all rows in evaluation_data and return overall accuracy."""
    with kbench.client.enable_cache():
        runs = single_task.evaluate(
            stop_condition=lambda runs: len(runs) == evaluation_data.shape[0],
            max_attempts=1,
            llm=[llm],
            evaluation_data=evaluation_data,
            n_jobs=100,
        )
    runs_df  = runs.as_dataframe()
    accuracy = float(runs_df["result"].str.get("is_correct").mean())

    result_cols = pd.DataFrame({
        "problem_id":     runs_df["problem_id"],
        "is_correct":     runs_df["result"].str.get("is_correct"),
        "model_response": runs_df["result"].str.get("model_response"),
    })
    enriched = result_cols.merge(full_data, on="problem_id", how="left")
    print_analysis(enriched)

    return accuracy

def run_benchmark(
    N            = 100,
    seed         = 86,
    no_op_keys      = "sample",
    no_op_keys_pool = ["j", "k", "e"],
    draw         = None,
    rules        = None,
    edit   = None,
    param_ranges = [
        ("h_size",  5,   60, int),
        ("w_size",  3,   60, int),
        ("n_combo", 1,   60, int),
        ("d_size",  0.3, 0.6, float),
    ],
) -> Any:
    """Build the evaluation dataset and run the full benchmark, returning accuracy."""
    eval_df, full_df = build(N=N, seed=seed, no_op_keys=no_op_keys, no_op_keys_pool=no_op_keys_pool,
                             rules=rules, param_ranges=param_ranges, draw=draw,
                             edit=edit)
    return batch_task.run(kbench.llm, eval_df, full_df)


if __name__ == "__main__":
    run_benchmark()

%choose Exec_Vim_Batch
# }}}KG
