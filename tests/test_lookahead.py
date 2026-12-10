import chess
import pytest

from flychess.lookahead import rank_children


def test_child_value_has_opponent_perspective_without_mutating_board():
    board = chess.Board()
    a, b = map(chess.Move.from_uci, ("e2e4", "d2d4"))
    priors = {a: 0., b: 1.}
    def values(children):
        assert [x.turn for x in children] == [chess.BLACK, chess.BLACK]
        return [-.2, .3]
    assert rank_children(board, [a, b], values, priors) == a
    assert not board.move_stack


def test_mate_overrides_model_and_prior():
    board = chess.Board()
    for m in ("f2f3","e7e5","g2g4"):
        board.push_uci(m)
    a,b = map(chess.Move.from_uci, ("d8h4","d7d6"))
    assert rank_children(board, [a,b], lambda children:[-1.], {a:-10., b:10.}) == a


def test_wrong_value_count_fails_instead_of_silently_truncating():
    board=chess.Board()
    move=chess.Move.from_uci("e2e4")
    with pytest.raises(ValueError, match="one value"):
        rank_children(board, [move], lambda _children:[], {move:0.})
