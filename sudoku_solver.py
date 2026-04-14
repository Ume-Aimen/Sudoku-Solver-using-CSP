"""
CSP-Based Sudoku Solver
Implements: Backtracking Search + Forward Checking + AC-3
"""

import copy
from collections import deque


#  BOARD I/O

def read_board(filename):
    """Read a Sudoku board from a text file (9 lines, 9 digits each, 0 = empty)."""
    board = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                row = [int(c) for c in line]
                board.append(row)
    return board


def print_board(board, title=""):
    """Pretty-print a 9×9 Sudoku board."""
    if title:
        print(f"\n{'='*37}")
        print(f"  {title}")
        print(f"{'='*37}")
    print("┌───────┬───────┬───────┐")
    for i, row in enumerate(board):
        if i in (3, 6):
            print("├───────┼───────┼───────┤")
        line = "│"
        for j, val in enumerate(row):
            cell = str(val) if val != 0 else '.'
            line += f" {cell}"
            if j in (2, 5):
                line += " │"
        line += " │"
        print(line)
    print("└───────┴───────┴───────┘")


#  CSP REPRESENTATION

def board_to_domains(board):
    """
    Convert a board to a domains dictionary.
    domains[(r,c)] = set of possible values for cell (r,c).
    Pre-filled cells have a singleton domain.
    """
    domains = {}
    for r in range(9):
        for c in range(9):
            if board[r][c] != 0:
                domains[(r, c)] = {board[r][c]}
            else:
                domains[(r, c)] = set(range(1, 10))
    return domains


def get_peers(r, c):
    """
    Return the set of all cells that share a constraint with (r,c):
    same row, same column, or same 3×3 box.
    """
    peers = set()
    # Same row
    for col in range(9):
        if col != c:
            peers.add((r, col))
    # Same column
    for row in range(9):
        if row != r:
            peers.add((row, c))
    # Same 3×3 box
    box_r, box_c = 3 * (r // 3), 3 * (c // 3)
    for row in range(box_r, box_r + 3):
        for col in range(box_c, box_c + 3):
            if (row, col) != (r, c):
                peers.add((row, col))
    return peers


# Pre-compute peers for every cell (used repeatedly)
PEERS = {(r, c): get_peers(r, c) for r in range(9) for c in range(9)}


def get_arcs():
    """Return all directed arcs (Xi, Xj) for the Sudoku CSP."""
    arcs = []
    for cell in [(r, c) for r in range(9) for c in range(9)]:
        for peer in PEERS[cell]:
            arcs.append((cell, peer))
    return arcs


#  AC-3  (Arc Consistency)

def ac3(domains):
    """
    AC-3 algorithm.
    Reduces domains by enforcing arc consistency.
    Returns False if a domain becomes empty (no solution), True otherwise.
    """
    queue = deque(get_arcs())

    while queue:
        (xi, xj) = queue.popleft()
        if revise(domains, xi, xj):
            if len(domains[xi]) == 0:
                return False          # Domain wiped out → no solution
            for xk in PEERS[xi]:
                if xk != xj:
                    queue.append((xk, xi))
    return True


def revise(domains, xi, xj):
    """
    Remove values from domains[xi] that have no consistent value in domains[xj].
    For Sudoku's all-different constraint: xi ≠ xj.
    A value `val` in xi has NO support in xj only when xj's domain is the
    singleton {val} — meaning xj is forced to equal val, making xi=val impossible.
    Returns True if domains[xi] was revised.
    """
    revised = False
    for val in set(domains[xi]):          # copy to allow removal during iteration
        # No support exists only when xj can ONLY be val (singleton {val})
        if domains[xj] == {val}:
            domains[xi].discard(val)
            revised = True
    return revised

#  FORWARD CHECKING

def forward_check(domains, var, value):
    """
    After assigning `value` to `var`, remove `value` from all peers' domains.
    Returns False if any peer's domain becomes empty.
    """
    for peer in PEERS[var]:
        if value in domains[peer]:
            domains[peer].discard(value)
            if len(domains[peer]) == 0:
                return False    # Constraint violation detected early
    return True


#  VARIABLE SELECTION  (MRV heuristic)

def select_unassigned_variable(domains):
    """
    Minimum Remaining Values (MRV) heuristic:
    Choose the unassigned cell with the fewest legal values.
    """
    unassigned = [(cell, len(dom)) for cell, dom in domains.items()
                  if len(dom) > 1]
    if not unassigned:
        return None
    # Return cell with smallest domain size
    return min(unassigned, key=lambda x: x[1])[0]


def is_complete(domains):
    """Return True if every cell has exactly one value (solved)."""
    return all(len(dom) == 1 for dom in domains.values())


def domains_to_board(domains):
    """Convert domains back to a 9×9 list of lists."""
    board = [[0] * 9 for _ in range(9)]
    for (r, c), dom in domains.items():
        if len(dom) == 1:
            board[r][c] = next(iter(dom))
    return board


#  BACKTRACKING SEARCH

# Global counters (reset before each puzzle)
backtrack_calls = 0
backtrack_failures = 0


def backtrack(domains):
    """
    Recursive backtracking search with forward checking + AC-3 propagation.
    Returns solved domains dict or None on failure.
    """
    global backtrack_calls, backtrack_failures
    backtrack_calls += 1

    # Base case: all cells assigned
    if is_complete(domains):
        return domains

    # Choose next variable using MRV heuristic
    var = select_unassigned_variable(domains)
    if var is None:
        return domains

    # Try each value in the domain (ordered smallest first)
    for value in sorted(domains[var]):
        # Deep-copy domains to allow full backtracking
        new_domains = copy.deepcopy(domains)
        new_domains[var] = {value}    # Assign

        # Step 1 – Forward checking: remove value from all peers' domains
        if not forward_check(new_domains, var, value):
            continue   # Immediate conflict, try next value

        # Step 2 – AC-3: propagate constraints further to catch deeper conflicts
        if not ac3(new_domains):
            continue   # AC-3 wiped out a domain, try next value

        result = backtrack(new_domains)
        if result is not None:
            return result

    # All values failed → backtrack
    backtrack_failures += 1
    return None


#  MAIN SOLVER  (AC-3 + Backtracking)

def solve(board, puzzle_name=""):
    """
    Full pipeline:
      1. Build domains from the board.
      2. Run AC-3 for initial constraint propagation.
      3. Run backtracking with forward checking.
    Returns (solved_board, bt_calls, bt_failures).
    """
    global backtrack_calls, backtrack_failures
    backtrack_calls = 0
    backtrack_failures = 0

    domains = board_to_domains(board)

    print(f"\n[{puzzle_name}] Running AC-3 …", end=" ")
    if not ac3(domains):
        print("AC-3 detected no solution!")
        return None, 0, 0
    print("done.")

    # Check if AC-3 already solved it
    if is_complete(domains):
        print(f"[{puzzle_name}] Solved by AC-3 alone (no backtracking needed).")
        return domains_to_board(domains), 0, 0

    print(f"[{puzzle_name}] Running backtracking search …", end=" ")
    result = backtrack(domains)
    print("done.")

    if result is None:
        print(f"[{puzzle_name}] No solution found!")
        return None, backtrack_calls, backtrack_failures

    return domains_to_board(result), backtrack_calls, backtrack_failures


# 
#  VALIDATION
# 

def is_valid_solution(board):
    """Verify that the solved board satisfies all Sudoku constraints."""
    digits = set(range(1, 10))
    # Check rows
    for row in board:
        if set(row) != digits:
            return False
    # Check columns
    for c in range(9):
        if {board[r][c] for r in range(9)} != digits:
            return False
    # Check 3×3 boxes
    for br in range(3):
        for bc in range(3):
            box = {board[br*3+r][bc*3+c] for r in range(3) for c in range(3)}
            if box != digits:
                return False
    return True


# 
#  ENTRY POINT
# 

if __name__ == "__main__":
    puzzles = [
        ("easy.txt",       "Easy"),
        ("medium.txt",     "Medium"),
        ("hard.txt",       "Hard"),
        ("veryhard.txt",   "Very Hard"),
    ]

    summary = []

    for filename, label in puzzles:
        print(f"\n{'#'*45}")
        print(f"  Puzzle: {label}  ({filename})")
        print(f"{'#'*45}")

        try:
            board = read_board(filename)
        except FileNotFoundError:
            print(f"  *** File '{filename}' not found – skipping. ***")
            continue

        print_board(board, title=f"Input – {label}")

        solution, bt_calls, bt_fails = solve(board, label)

        if solution:
            print_board(solution, title=f"Solution – {label}")
            valid = is_valid_solution(solution)
            print(f"  Solution valid : {valid}")
        else:
            print(f"  Could NOT solve {label}!")

        print(f"\n  ┌─ Statistics ─────────────────────────")
        print(f"  │  BACKTRACK calls    : {bt_calls}")
        print(f"  │  BACKTRACK failures : {bt_fails}")
        print(f"  └──────────────────────────────────────")

        summary.append((label, bt_calls, bt_fails,
                        "✓ Valid" if solution and is_valid_solution(solution) else "✗ Failed"))

    # Final summary table
    print(f"\n\n{'='*55}")
    print(f"  SUMMARY")
    print(f"{'='*55}")
    print(f"  {'Puzzle':<12} {'BT Calls':>10} {'BT Failures':>13} {'Result':>10}")
    print(f"  {'-'*51}")
    for label, calls, fails, result in summary:
        print(f"  {label:<12} {calls:>10} {fails:>13} {result:>10}")
    print(f"{'='*55}\n")
