import numpy as np 
import matplotlib.pyplot as plt
from othello_AIs import *
from othello import *

def play_othello():
    """
    Play a game of Othello vs yourself. I used this function to 
    debug my Othello game logic. You could write tests for the 
    functions insead, but it is much easier to catch flaws when 
    you can see the board displayed yourself, as it gives a clear
    view of what moves should be legal. 
    """
    othello_state = Othello_state()
    next_player = BLACK

    fig, ax = plt.subplots(figsize=(7, 7))
    while plt.fignum_exists(fig.number):

        # end/pass
        lm_self = othello_state.current_legal_moves(next_player)
        lm_opp  = othello_state.current_legal_moves(-next_player)
        if not lm_self.any() and not lm_opp.any():
            # game over
            othello_state.display_state(show_legal_for=None, ax=ax)
            break

        if not lm_self.any():
            # pass to next player
            next_player = -next_player
            continue

        # draw current state and legal moves
        othello_state.display_state(show_legal_for=next_player, ax=ax)

        # wait for the click 
        pts = plt.ginput(1, timeout=-1)
        if not pts:
            break
        x, y = pts[0]
        r, c = int(round(y)), int(round(x))
        if 0 <= r < othello_state.board_size and 0 <= c < othello_state.board_size and lm_self[r, c]:
            othello_state.play_move((r, c), next_player)
            next_player = -next_player 

    plt.close(fig)

def play_vs_AI(
        AI:OthelloAI, 
        human=BLACK, 
        delay: float = 1, 
        seed:int | None=None
    ):
    """
    User vs AI opponent.
    - human: which color the human plays (BLACK or WHITE).
    - delay: A small pause after the AI's move so you can better 
             track what move was played. 
    """
    state = Othello_state()
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(7, 7))

    last_pass = False
    next_player = human
    while plt.fignum_exists(fig.number):
        legal = state.current_legal_moves(next_player)

        # pass and game over 
        if not legal.any():
            if last_pass:
                state.display_state(show_legal_for=None, ax=ax)  # final board
                break  # Both sides passed, so no legal moves.
            last_pass = True
            next_player = -next_player
            continue

        # Draw current state with legal markers
        state.display_state(show_legal_for=next_player, ax=ax)

        if next_player == human:
            # ----- Human turn -----
            pts = plt.ginput(1, timeout=-1)  # wait for the click
            if not pts:
                break
            x, y = pts[0]
            r, c = int(round(y)), int(round(x))

            # validate click
            if 0 <= r < state.board_size and 0 <= c < state.board_size and legal[r, c]:
                state.play_move((r, c), next_player)
                next_player = -next_player
                last_pass = False

        else:

            state.display_state(show_legal_for=next_player, ax=ax)  
            plt.pause(delay)

            # ----- AI turn -----
            move = AI.forward(state, rng)

            # Validate move legality:
            r, c = int(move[0]), int(move[1]) 
            if not (0 <= r < state.board_size and 0 <= c < state.board_size):
                raise ValueError(f"Move out of bounds: {(r, c)}")
            if not bool(legal[r, c]):             
                raise ValueError(f"Illegal move: {(r, c)}")

            # Update board-state
            state.play_move(move, next_player)

            next_player = -next_player
            last_pass = False

    plt.pause(10)
    plt.close(fig)

if __name__ == "__main__":

    play_othello()


    # play_vs_AI(AI=One_Step_MinMax(player=WHITE), human=BLACK, delay=2)