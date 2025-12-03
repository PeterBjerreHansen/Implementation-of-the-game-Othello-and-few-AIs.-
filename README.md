# Othello 
Othello is a two player game with the objective of having the most stones of your color (black/white) by the end of the game. In each round the player places a stone somewhere on an 8 by 8 grid with the constraint that one or more of the opposing player's stones must be flipped. A stone is flipped when it becomes surrounded by two stones of opposing colors (in a new move) horizontally, vertically or diagonally. The best way to get a feeling for the transistion-funciton is to just [play a game online](https://www.eothello.com/). 

## Game Implementation
In the ```othello.py``` file functions for the core game-logic is implemented. The ```Othello_state```-class has methods for finding legal moves given a board-state, updating the board given a played move and plotting the board-state. The turn-taking aspect of the game is handled in seperate functions for playing the game. 

The the game-logic functions have no tests, as correctness is easier tested by just playing the game interactively through the ```play_othello.py```-script. 

## A few simple Othello AIs
In the ```othello_AIs.py``` script there are a few implementations of simple Othello-playing strategies. The *random* strategy makes random legal moves. The a *greedy* strategy makes the move that will turn the most of the opponent's stones. The *MinMax* strategy is an implementation of minmax tree-search with negmax $\alpha-\beta$ pruning for efficency. This strategy also takes in a heuristic board-evaluation function, as just counting the number of stones of your color turns out to be a very bad heuristic. Lastly, I have a simple (and slow) MCTS implementation that works but is trounced minmax search when we fix the compute budget. 

In the ```ai_areana.py``` you can make the AIs play each other to gauge the performance. Among the above strategies the minmax tree-search with a good board evaluation heuristic performs the best. 

## Why? 
My primary motivation for implementing the Othello game myself so that I can generate games using a random policy, since I want train my own [OthelloGPT](https://arxiv.org/abs/2210.13382). I just could not pass up on a good opportunity to implement a few of these classic strategies. 