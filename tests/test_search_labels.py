import chess
import chess.engine
import pytest

from flychess.search_labels import labels_from_pv, position_key, split_game, verify_rows


def test_teacher_labels_flip_both_score_and_wdl_for_black():
    b=chess.Board()
    b.push_uci("e2e4")
    x={"pv":[chess.Move.from_uci("e7e5")],"score":chess.engine.PovScore(chess.engine.Cp(-70), chess.WHITE),
       "wdl":chess.engine.PovWdl(chess.engine.Wdl(150,550,300), chess.WHITE)}
    row=labels_from_pv(b,[x])[0]
    assert row["cp"]==70 and row["mate_in"] is None and row["wdl_permille"]==[300,550,150]
    with pytest.raises(ValueError, match="duplicate"):
        labels_from_pv(b,[x,x])


def test_mate_is_separate_from_centipawns():
    b=chess.Board()
    x={"pv":[chess.Move.from_uci("e2e4")],"score":chess.engine.PovScore(chess.engine.Mate(4), chess.WHITE),
       "wdl":chess.engine.PovWdl(chess.engine.Wdl(1000,0,0), chess.WHITE)}
    row=labels_from_pv(b,[x])[0]
    assert row["cp"] is None and row["mate_in"]==4


def test_split_and_duplicate_guard_are_game_and_position_aware():
    a=chess.Board()
    b=a.copy()
    for m in ("g1f3","g8f6","f3g1","f6g8"):
        b.push_uci(m)
    assert a.fen()!=b.fen() and position_key(a)==position_key(b)
    row={"game":3,"split":split_game(9,3),"fen":a.fen(),"board_key":position_key(a),"candidates":[{}]}
    assert verify_rows([row])["positions"]==1
    with pytest.raises(ValueError, match="duplicate"):
        verify_rows([row,{**row,"game":7,"fen":b.fen()}])
