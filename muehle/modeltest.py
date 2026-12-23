from muehle.train import evaluate
from muehle.dqn_player import DQNPlayer
from muehle.players import MinimaxPlayer

net = DQNPlayer("checkpoint.pt").net
for lvl in ("easy", "medium", "hard"):
    print(lvl, evaluate(net, MinimaxPlayer.level(lvl, seed=0), games=100, seed=0))