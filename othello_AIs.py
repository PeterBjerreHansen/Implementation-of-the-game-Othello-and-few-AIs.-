from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Callable
import numpy as np
from othello import *

class OthelloAI(ABC):
    """
    Abstract interface for Othello strategies.

    Contract:
      - Do NOT mutate `state` (the arena will apply the move).
      - Choose a move for `player` using ONLY the provided legal moves.
      - Return a tuple (r, c) that MUST be one of `legal_coords`.
    """
    def __init__(self, player: int):
        self.player = player

    @abstractmethod
    def forward(
        self,
        state: Othello_state,
        rng: np.random.Generator,
    ) -> Tuple[int, int]:
        """Return a legal move (r, c) for `player` without mutating `state`."""
        pass
    
class RandomAI(OthelloAI):

    def __init__(self, player: int):
        super().__init__(player)

    def forward(
        self,
        state:Othello_state, 
        rng:np.random.Generator
    ) -> Tuple[int, int]:
        legal = state.current_legal_moves(player=self.player)
        legal_coords= np.argwhere(legal)
        i = rng.integers(len(legal_coords))
        out = tuple(legal_coords[i])
        return out
    
class GreedyAI(OthelloAI):

    def __init__(self, player: int):
        super().__init__(player)

    def forward(
        self,
        state:Othello_state, 
        rng:np.random.Generator
    ) -> Tuple[int, int]:
        legal = state.current_legal_moves(player=self.player)
        legal_coords = np.argwhere(legal)
        
        if len(legal_coords) == 0: 
            raise ValueError("No legal moves.")
        scores = []
        for i in range(len(legal_coords)):

            coordinate = tuple(legal_coords[i])
            hypothetical_board = hypothetical_move(
                board=state.board, 
                move_coordinate=coordinate, 
                player=self.player
            )
            scores.append((hypothetical_board == self.player).sum())
        return tuple(legal_coords[np.argmax(scores)])
    
class One_Step_MinMax(OthelloAI):

    def __init__(self, player: int, eval_fn:Callable):
        super().__init__(player)
        self.eval_fn = eval_fn
        
    def forward(
        self,
        state:Othello_state, 
        rng:np.random.Generator, 
    ) -> Tuple[int, int]:
        legal = state.current_legal_moves(player=self.player)
        legal_coords = np.argwhere(legal)
        if len(legal_coords) == 0:
            raise ValueError("OneStepMinimax: no legal moves for current player")
        
        best_so_far = -1e5
        best_indices = []
        for idx, coordinate in enumerate(legal_coords):
            
            # My move
            hyp_board = hypothetical_move(state.board, tuple(coordinate),self.player)

            # Options for opponent
            opp_legal = legal_moves(hyp_board, -self.player)
            opp_coords = np.argwhere(opp_legal)
            
            if len(opp_coords) == 0:
                worst_score = 1e5 # opponent must pass round. Worst score is high. 
            else:
                worst_score = 1e5
                for opp_coord in opp_coords:

                    # Opponent's move
                    two_step_board = hypothetical_move(
                        board=hyp_board, 
                        move_coordinate=tuple(opp_coord), 
                        player=-self.player # opponent
                    )

                    # calculate the scores
                    score = self.eval_fn(board=two_step_board, player=self.player)

                    # "min"-part of the minmax strategy. 
                    worst_score = min(worst_score, score)
                    if worst_score <= best_so_far:
                        break

            # Use max of the mins. 
            if worst_score > best_so_far:
                best_so_far = worst_score
                best_indices = [idx]
            elif worst_score == best_so_far:
                best_indices.append(idx)

        # Tie-break randomly among best
        pick = int(best_indices[rng.integers(len(best_indices))])
        return tuple(legal_coords[pick])

############### For Alpha Beta Pruning Algorithm #################
class MinMax(OthelloAI): 

    def __init__(self, player: int, depth:int, eval_fn=Callable):
        super().__init__(player)
        self.depth = depth
        self.eval_fn = eval_fn
        
    def forward( 
        self,
        state:Othello_state, 
        rng:np.random.Generator
    ) -> Tuple[int, int]:
        
        _, move = minimax_n(state.board, self.player, self.depth, rng, eval_fn=self.eval_fn) 
        return move 

def minimax_n(
    root_board: np.ndarray,
    root_player: int,
    depth: int,
    rng: np.random.Generator,
    eval_fn: Callable[[np.ndarray, int], float]
) -> Tuple[float, tuple[int, int] | None]:
    """Negamax α–β."""

    n = root_board.shape[0]
    NEG_INF, POS_INF = -float("inf"), float("inf")

    def search(board: np.ndarray, player: int, d: int, alpha: float, beta: float):
        legal = legal_moves(board, player)
        opp_legal = legal_moves(board, -player)

        if d == 0 or (not legal.any() and not opp_legal.any()):
            return eval_fn(board, player), None

        if not legal.any():  # pass
            val, _ = search(board, -player, d, -beta, -alpha)
            return -val, None

        coords = np.argwhere(legal)
        # light move ordering: corners first
        corners = {(0,0),(0,n-1),(n-1,0),(n-1,n-1)}
        coords = sorted((tuple(map(int, rc)) for rc in coords),
                        key=lambda rc: 0 if rc in corners else 1)

        best_val = NEG_INF
        best_moves: list[tuple[int,int]] = []
        for (r, c) in coords:
            child = hypothetical_move(board, (r, c), player)
            val, _ = search(child, -player, d-1, -beta, -alpha)
            val = -val
            if val > best_val:
                best_val = val
                best_moves = [(r, c)]
            elif val == best_val:
                best_moves.append((r, c))
            if val > alpha:
                alpha = val
                if alpha >= beta:
                    break

        move = None
        if best_moves:
            move = best_moves[int(rng.integers(len(best_moves)))]
        return best_val, move

    return search(root_board, root_player, depth, NEG_INF, POS_INF)

def eval_heuristic(board: np.ndarray, player: int) -> float:
    """
    Heuristic board-evaluation for Othello. 
    """
    opp = -player
    n = board.shape[0]

    # 1) Mobility
    my_mob  = np.count_nonzero(legal_moves(board, player))
    opp_mob = np.count_nonzero(legal_moves(board, opp))
    mobility = 0 if (my_mob + opp_mob) == 0 else 100 * (my_mob - opp_mob) / (my_mob + opp_mob)

    # 2) Corners
    corners = [(0,0),(0,n-1),(n-1,0),(n-1,n-1)]
    my_corners  = sum(board[r,c] == player for r,c in corners)
    opp_corners = sum(board[r,c] == opp    for r,c in corners)
    corner_score = 800 * (my_corners - opp_corners)

    # 3) Corner adjacency penalty (X/C squares)
    xs = [(1,1),(1,n-2),(n-2,1),(n-2,n-2)]
    bad_adj = sum(board[r,c] == player for r,c in xs) - sum(board[r,c] == opp for r,c in xs)
    x_penalty = -120 * bad_adj

    # 4) Positional weights (piece-square table)
    PST = np.array([
        [120,-20, 20,  5,  5, 20,-20,120],
        [-20,-40, -5, -5, -5, -5,-40,-20],
        [ 20, -5, 15,  3,  3, 15, -5, 20],
        [  5, -5,  3,  3,  3,  3, -5,  5],
        [  5, -5,  3,  3,  3,  3, -5,  5],
        [ 20, -5, 15,  3,  3, 15, -5, 20],
        [-20,-40, -5, -5, -5, -5,-40,-20],
        [120,-20, 20,  5,  5, 20,-20,120],
    ], dtype=float)

    # If n != 8, rescale or skip PST
    pst_score = 0.0
    if n == 8:
        pst_score = float(np.sum(PST * (board == player)) - np.sum(PST * (board == opp)))

    # 5) Endgame: if few empties, fall back to exact disc diff
    empties = np.count_nonzero(board == 0)
    if empties <= 10:
        discs = int(np.sum(board == player)) - int(np.sum(board == opp))
        return discs * 1000  # make terminal-ish states dominate

    return corner_score + mobility + x_penalty + pst_score

def eval_n_stones(board: np.ndarray, player: int) -> float:
    return int(np.sum(board == player)) - int(np.sum(board == -player))

############### Monte-Carlo Tree Search #################

# --- Node ---------------------------------------------------------------
class node: 
    __slots__ = ("board","player","parent","move","children","visits","value")

    def __init__(self, parent, board: np.ndarray, player: int, move: Optional[Tuple[int,int]] = None):
        self.board   = board
        self.player  = int(player)
        self.parent  = parent
        self.move    = move  # move from parent -> this node (None for root / pass)
        self.children: List[node] = []
        self.visits  = 0
        self.value   = 0.0

    def expand(self) -> None:
        """Lazy expansion: only build children the first time."""
        if self.children:
            return
        legal = legal_moves(self.board, self.player)
        coords = np.argwhere(legal)
        self.children = []
        for (r, c) in coords:
            rc = (int(r), int(c))
            hyp = hypothetical_move(self.board, rc, self.player)
            self.children.append(node(parent=self, board=hyp, player=-self.player, move=rc))

    def backprop(self, outcome: float) -> None:
        nd = self
        while nd is not None:
            nd.visits += 1
            nd.value  += outcome
            nd = nd.parent

    # ----------- Pruning helpers -----------
    def _drop_subtree(self) -> None:
        """Recursively detach subtree so it can be GC'd."""
        for ch in self.children:
            ch._drop_subtree()
        self.children = []
        self.parent   = None

    def prune_to(self, keep_child: "node") -> "node":
        """Keep only `keep_child` subtree, drop siblings, and return new root."""
        for ch in self.children:
            if ch is not keep_child:
                ch._drop_subtree()
        keep_child.parent = None
        self.children = []  # detach list on old root
        return keep_child

# --- UCB selection ------------------------------------------------------
def ucb_scores(nodes: List[node], c: float) -> List[float]:
    scores = []
    for nd in nodes:
        if nd.visits == 0:
            scores.append(float("inf"))
        else:
            parent_visits = max(1, nd.parent.visits if nd.parent is not None else 1)
            scores.append((nd.value / nd.visits) + c * np.sqrt(np.log(parent_visits) / nd.visits))
    return scores

def ucb_sample_choice(nodes: List[node], c: float, rng: np.random.Generator) -> node:
    scores = ucb_scores(nodes, c)
    m = max(scores)
    best = [i for i, s in enumerate(scores) if s == m]
    return nodes[int(best[int(rng.integers(len(best)))])]

# --- Rollout ------------------------------------------------
def random_simulation_from_state(root_board: np.ndarray, next_player: int, my_int: int, rng: np.random.Generator) -> float:
    state = Othello_state()
    state.board = root_board.copy()
    p = int(next_player)
    while True:
        lm = legal_moves(state.board, p)
        lm_opp = legal_moves(state.board, -p)
        if not lm.any() and not lm_opp.any():
            break
        if not lm.any():
            p = -p
            continue
        coords = np.argwhere(lm)
        r, c = map(int, coords[int(rng.integers(len(coords)))])
        state.board = hypothetical_move(state.board, (r, c), p)
        p = -p
    my = int(np.sum(state.board == my_int))
    op = int(np.sum(state.board == -my_int))
    if my > op:  return 1.0
    if my < op:  return 0.0
    return 0.5

# --- One MCTS “thinking” burst from current root -----------------------
def MCTS_sample(root_node: node, rng: np.random.Generator, N: int = 100, c_ucb: float = 2.0) -> node:
    for _ in range(N):
        cur = root_node
        while True:
            if not cur.children:
                if cur.visits > 0:           # expand only after a prior visit
                    cur.expand()
                    if cur.children:
                        cur = ucb_sample_choice(cur.children, c=c_ucb, rng=rng)
                # rollout from leaf (visited or just created)
                outcome = random_simulation_from_state(
                    root_board=cur.board, next_player=cur.player, my_int=root_node.player, rng=rng
                )
                cur.backprop(outcome)
                break
            else:
                cur = ucb_sample_choice(cur.children, c=c_ucb, rng=rng)
    return root_node

# --- AI wrapper with elegant reuse + pruning ---------------------------
class MCTS_AI:
    def __init__(self, player: int, sims_per_move: int = 200, c_ucb: float = 1.4, seed: int | None = None):
        self.player = int(player)
        self.N      = int(sims_per_move)
        self.c_ucb  = float(c_ucb)
        self.rng    = np.random.default_rng(seed)
        self.root: node | None = None

    def _match_child_by_board(self, parent: node, board: np.ndarray) -> node | None:
        for ch in parent.children:
            if np.array_equal(ch.board, board) and ch.player == self.player:
                return ch
        return None

    def _sync_root_to(self, board: np.ndarray) -> None:
        """
        Re-root to (board, self.player) while creating the fewest new nodes.
        Tries:
          1) exact match at current root,
          2) two-ply match (we moved, opp moved),
        else: create fresh root.
        """
        if self.root is not None and self.root.player == self.player:
            if np.array_equal(self.root.board, board):
                return
            # two-ply relink
            if not self.root.children:
                self.root.expand()
            for ch in self.root.children:
                if not ch.children:
                    ch.expand()
                nxt = self._match_child_by_board(ch, board)
                if nxt is not None:
                    self.root = ch.prune_to(nxt)  # prune
                    return
        # fallback: new root (no reuse this turn)
        self.root = node(parent=None, board=board.copy(), player=self.player)

    def forward(self, state: Othello_state, rng: np.random.Generator) -> tuple[int,int]:
        legal = legal_moves(state.board, self.player)
        if not legal.any():
            raise ValueError("MCTS_AI: no legal moves for current player")

        # Re-root (or create fresh root), then ensure root has children
        self._sync_root_to(state.board)
        self.root.expand()

        # Think N simulations from this root
        MCTS_sample(self.root, self.rng, N=self.N, c_ucb=self.c_ucb)

        # Choose robust child (max visits), tie-break randomly
        max_vis = max(ch.visits for ch in self.root.children)
        best = [ch for ch in self.root.children if ch.visits == max_vis]
        chosen = best[int(self.rng.integers(len(best)))]
        move = chosen.move

        # **Prune**: keep only the chosen line (re-root), drop siblings/subtrees
        self.root = self.root.prune_to(chosen)

        return move

if __name__ == "__main__":

    seed = 10 
    rng = np.random.default_rng(seed)
    init_state = Othello_state()
    init_node = node(parent=None, board=init_state.board, player=1)
