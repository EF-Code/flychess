import io

import chess
import chess.pgn
import pytest

from flychess.arena import OPENINGS, counts, material_policy, play, random_legal


def test_openings_are_distinct_and_legal():
    seen = set()
    for _, prefix in OPENINGS:
        board = chess.Board()
        for uci in prefix.split():
            board.push_uci(uci)
        assert not board.is_game_over()
        assert board.fen() not in seen
        seen.add(board.fen())


def test_capped_games_are_not_draws_and_can_be_replayed():
    g = play(OPENINGS[0], chess.WHITE, random_legal(3), material_policy(8),
             opponent_name="material", seed=8, max_plies=1)
    replay = chess.pgn.read_game(io.StringIO(g.pgn))
    assert not replay.errors and len(list(replay.mainline_moves())) == 5
    assert g.fly_moves == 1 and g.status == "unresolved" and replay.headers["Result"] == "*"
    assert counts([g])["score_fraction_upper"] == 1
    assert counts([g])["score_fraction_lower"] == 0


def test_terminal_mate_is_a_win_for_correct_policy():
    opening = ("fixture", "f2f3 e7e5 g2g4")
    g = play(opening, chess.BLACK, lambda b: chess.Move.from_uci("d8h4"), random_legal(1),
             opponent_name="random", seed=1, max_plies=1)
    assert g.status == "win" and g.termination == "checkmate"
    assert counts([g])["score_fraction_lower"] == 1


def test_invalid_policy_move_and_zero_cap_fail():
    with pytest.raises(ValueError, match="illegal move"):
        play(OPENINGS[0], chess.WHITE, lambda b: chess.Move.null(), random_legal(1),
             opponent_name="random", seed=1, max_plies=1)
    with pytest.raises(ValueError, match="positive"):
        play(OPENINGS[0], chess.WHITE, random_legal(0), random_legal(1),
             opponent_name="random", seed=1, max_plies=0)


def test_pgn_starts_from_a_supplied_midgame_position():
    fen="6k1/5ppp/8/8/8/6P1/5PBP/6K1 w - - 0 33"
    g=play(("held-position",""),chess.BLACK,random_legal(3),random_legal(4),opponent_name="random",
           seed=4,max_plies=2,start_fen=fen)
    replay=chess.pgn.read_game(io.StringIO(g.pgn))
    assert replay.board().fen()==fen and not replay.errors
    assert len(list(replay.mainline_moves()))==g.played_plies
