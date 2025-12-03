import numpy as np 
import matplotlib.pyplot as plt
from othello_AIs import *
from othello import *
import time

def AI_vs_AI(
        AI_1:OthelloAI, 
        AI_2:OthelloAI, 
        delay: float = 1, 
        seed:int | None=None,
        plotting:bool=True
    ):
    """
    Human (click) vs random but legal opponent.
    - human: which color the human plays (BLACK or WHITE)
    - delay: small pause after the AI move so you can see it
    - seed:  RNG seed for reproducibility
    """
    state = Othello_state()
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(7, 7))
    i=1
    last_pass = False
    next_player = AI_1.player # AI 1 starts
    while plt.fignum_exists(fig.number):

        legal = state.current_legal_moves(next_player)

        # pass / game over logic
        if not legal.any():
            if last_pass:
                state.display_state(show_legal_for=None, ax=ax)
                break  # both sides passed consecutively
            last_pass = True
            next_player = -next_player
            continue

        # Draw current state with legal markers for the side to move
        state.display_state(show_legal_for=next_player, ax=ax)

        if next_player == AI_1.player:
            # Plotting
            state.display_state(show_legal_for=AI_1.player, ax=ax)  
            plt.pause(delay)

            # Query AI for move
            move = AI_1.forward(state, rng)

            # Validate move legality:
            r, c = int(move[0]), int(move[1]) 
            if not (0 <= r < state.board_size and 0 <= c < state.board_size):
                raise ValueError(f"Move out of bounds: {(r, c)}")
            if not bool(legal[r, c]):             
                raise ValueError(f"Illegal move: {(r, c)}")

            # Update board-state
            state.play_move(move, AI_1.player)
            next_player = -next_player
            last_pass = False

        else:

            # Plotting
            state.display_state(show_legal_for=AI_2.player, ax=ax)  
            plt.pause(delay)

            # Query AI for move
            move = AI_2.forward(state, rng)

            # Validate move legality:
            r, c = int(move[0]), int(move[1]) 
            if not (0 <= r < state.board_size and 0 <= c < state.board_size):
                raise ValueError(f"Move out of bounds: {(r, c)}")
            if not bool(legal[r, c]):             
                raise ValueError(f"Illegal move: {(r, c)}")

            # Update board-state
            state.play_move(move, AI_2.player)
            next_player = -next_player
            last_pass = False

    plt.pause(10)
    plt.close(fig)

def play_one_game(black_ai, white_ai, rng):
    state = Othello_state()
    next_player = BLACK

    while True:
        legal = legal_moves(state.board, next_player)
        opp_legal = legal_moves(state.board, -next_player)

        # game over: nobody can move
        if not legal.any() and not opp_legal.any():
            break

        # pass: current side has no move
        if not legal.any():
            next_player = -next_player
            continue

        # choose the AI for the side to move
        ai = black_ai if next_player == BLACK else white_ai

        # ask the AI *only when a move exists*
        move = ai.forward(state, rng)
        if move is None:
            raise RuntimeError("AI returned None despite legal moves being available.")

        r, c = int(move[0]), int(move[1])
        if not (0 <= r < state.board_size and 0 <= c < state.board_size) or not legal[r, c]:
            raise ValueError(f"Illegal move from AI: {(r, c)}")

        # apply move and switch
        state.board = hypothetical_move(state.board, (r, c), next_player)
        next_player = -next_player

    # score
    black = int(np.sum(state.board == BLACK))
    white = int(np.sum(state.board == WHITE))
    return np.sign(black - white)  # +1 black win, -1 white win, 0 draw

def benchmark(
    AI_1_cls,  
    AI_2_cls, 
    AI_1_params:dict, 
    AI_2_params:dict,
    rounds: int,
    seed: int | None = None,
):
    rng = np.random.default_rng(seed)
    AI_1_wins = AI_2_wins = draws = 0
    for g in range(rounds):

        # Alternate who is Black (Black always starts)
        ai1_is_black = (g % 2 == 0)

        if ai1_is_black: 
            black_ai = AI_1_cls(player=1,  **AI_1_params)
            white_ai = AI_2_cls(player=-1, **AI_2_params)
        else: 
            black_ai = AI_2_cls(player=1, **AI_2_params)
            white_ai = AI_1_cls(player=-1,  **AI_1_params) 

        did_black_win = play_one_game(black_ai, white_ai, rng) # 1:yes, -1:no, 0 draw
        if (did_black_win == 1):
            if ai1_is_black: 
                AI_1_wins += 1
            else:            
                AI_2_wins += 1
        elif (did_black_win == -1):
            if ai1_is_black: 
                AI_2_wins += 1
            else:            
                AI_1_wins += 1
        else:
            draws += 1

    return {
        "AI_1_winrate": AI_1_wins / rounds,
        "AI_2_winrate": AI_2_wins / rounds,
        "draw_rate": draws / rounds,
    }

if __name__ == "__main__":

    # Minmax performas surprisingly poorly with the n_stones eval, but very well 
    # with the Heuristic othello eval, which is a linear combination of 
    # heuristics used in "good posistion" scoring (like piece-value in chess). 
    start = time.time()
    rounds = 10
    out = benchmark(
        AI_1_cls = One_Step_MinMax,  
        AI_2_cls = MinMax,
        AI_1_params={"eval_fn":eval_heuristic},
        AI_2_params={"depth":3, "eval_fn":eval_heuristic},   
        rounds = rounds
    )
    stop = time.time()
    print("random vs minmax (d=2)", out, ", time:", round((stop - start) / rounds, 2))

    # start = time.time()
    # rounds = 1
    # out = benchmark(
    #     AI_1_cls = MinMax,  
    #     AI_2_cls = MCTS_AI,
    #     AI_1_params = {"depth":3, "eval_fn":eval_heuristic},
    #     AI_2_params = {"sims_per_move": 100, "c_ucb": 1.4},   
    #     rounds = rounds
    # )
    # stop = time.time()
    # print("minmax vs MCTS", out, ", time:", round((stop - start) / rounds, 2))
