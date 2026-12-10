from pathlib import Path

import chess
import pytest

from flychess.move_proposals import FEATURES,evaluate_features,handmade,shortlist


def test_full_legal_batch_and_board_restoration():
    b = chess.Board()
    b.push_uci("e2e4")
    before = b.fen(),b.move_stack[:]
    moves,x,mates = evaluate_features(b)
    assert set(moves)==set(b.legal_moves)
    assert len(moves)==len(x)==len(mates)==20
    assert all(len(row)==FEATURES for row in x)
    assert before==(b.fen(),b.move_stack)


def test_features_have_same_coordinates_after_color_mirror():
    b = chess.Board("4k3/8/4p3/3P4/3N4/8/8/4K3 w - - 0 27")
    left, x,_ = evaluate_features(b)
    right,y,_ = evaluate_features(b.mirror())
    scored = {m:row for m,row in zip(right,y)}
    for m, row in zip(left,x):
        other = chess.Move(chess.square_mirror(m.from_square),chess.square_mirror(m.to_square),
                           promotion=m.promotion)
        # Side-to-move ply counter may differ by one when colors swap.
        assert row[:6]+row[7:]==scored[other][:6]+scored[other][7:]


def test_mate_is_protected_independent_of_move_score():
    b = chess.Board("7k/5K2/6Q1/8/8/8/8/8 w - - 0 1")
    moves,x,mates = evaluate_features(b)
    assert any(mates)
    out = shortlist(moves,mates,[-1. if flag else 1. for flag in mates])
    assert len(out)==min(len(moves),4)
    assert mates[moves.index(out[0])]
    assert all(m in moves for m in out)


def test_batch_and_play_selectors_agree(monkeypatch):
    torch = pytest.importorskip("torch")
    for mod in ("numpy","safetensors","zstandard"):
        pytest.importorskip(mod)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from train_move_proposer import architecture, sorted_model
    from run_move_proposal_arena import selector
    b = chess.Board()
    moves,x,mate = evaluate_features(b)
    features = torch.tensor([x+[x[0]]])
    keep = torch.tensor([[True]*len(x)+[False]])
    mates = torch.tensor([mate+[False]])
    with torch.inference_mode():
        for arch in ("linear","mlp"):
            m = architecture(arch)
            indices = sorted_model(m,features,keep,mates)[0].tolist()
            assert [moves[i] for i in indices]==selector(b,"learned",m)
    assert shortlist(moves,mate,list(map(handmade,x)))==selector(b,"handcrafted")
