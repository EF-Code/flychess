from pathlib import Path

import chess
import pytest


@pytest.fixture
def modules(monkeypatch):
    for mod in ("zstandard","torch","safetensors","numpy"):
        pytest.importorskip(mod)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import label_sibling_pairs as label
    import train_sibling_ranker as rank
    import run_sibling_arena as arena
    return label, rank, arena


def test_label_selection_ignores_capture_that_changes_inventory(modules):
    label, _, _ = modules
    board = chess.Board("6k1/8/8/8/3p4/2P5/8/6K1 w - - 0 1")
    props = [{"uci":u,"wdl_permille":[w,1000-w,0]} for u,w in
             (("c3d4",780),("g1f2",450),("g1f1",25))]
    pair = label.select_pair(board,props)
    assert [row["uci"] for row,b,inv in pair] == ["g1f2","g1f1"]
    assert pair[0][2] == pair[1][2]


def test_dedup_compares_child_and_root_keys(modules):
    _, rank, _ = modules
    board = chess.Board()
    root = {"fen":board.fen(),"pair":[{"uci":"e2e3"},{"uci":"g1f3"}]}
    board.push_uci("e2e3")
    child = {"fen":board.fen(),"pair":None}
    assert rank.clean([root,child],set()) == [root]
    assert rank.clean([root],rank.keys_for(child)) == []


def test_direction_and_ties(modules):
    _, rank, _ = modules
    import torch
    from types import SimpleNamespace
    stub = SimpleNamespace(net=lambda x: x)
    margin, _ = rank.margin(stub,torch.tensor([[[0.1],[0.3]],[[0.2],[0.2]],[[.4],[0.1]]]))
    assert rank.tie_score(margin.numpy()).tolist() == [1.,.5,0.]


def test_encoder_bit_exact(modules):
    _, _, arena = modules
    import torch
    from run_lichess_value_study import encode
    board = chess.Board()
    boards = [board.copy()]
    for move in ("e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5c6","d7c6","e1g1"):
        board.push_uci(move)
        boards.append(board.copy())
    assert torch.equal(encode(boards),arena.fast_encode(boards))


def test_equal_clock_flag_result(modules):
    _, _, arena = modules
    selector = lambda board: next(iter(board.legal_moves))
    ticks = iter([0, 2_001_000_000])
    result = arena.timed_game("fixture",chess.STARTING_FEN,chess.WHITE,1701,selector,selector,
                              "material",now=lambda: next(ticks))
    assert (result.status,result.termination,result.played_plies) == ("loss","time_forfeit",0)


def test_shortlist_requires_distinct_legal_moves(modules):
    _, _, arena = modules
    from flychess.value_search import choose_two_ply
    b = chess.Board()
    e4 = chess.Move.from_uci("e2e4")
    with pytest.raises(ValueError,match="distinct and legal"):
        choose_two_ply(b,lambda leaves:[0.]*len(leaves),root_moves=[e4,e4])
    assert arena.make_policy(None,"quiet-slot")(b) in b.legal_moves
