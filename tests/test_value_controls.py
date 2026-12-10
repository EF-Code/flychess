from collections import Counter

import chess
import pytest

from flychess.flynet import generate_flynet_graph
from flychess.value_controls import rewire_graph
from flychess.value_search import choose_two_ply


def test_rewire_preserves_signed_degrees_and_ports():
    pytest.importorskip("numpy")
    a=generate_flynet_graph(node_count=64,edge_count=192,input_nodes=12,readout_nodes=16,seed=2)
    b=rewire_graph(a,5)
    for key in ("edge_source","edge_target"):
        assert Counter(zip(getattr(a,key),a.edge_sign))==Counter(zip(getattr(b,key),b.edge_sign))
    assert a.input_nodes==b.input_nodes and a.readout_nodes==b.readout_nodes
    assert len(set(zip(b.edge_source,b.edge_target)))==b.edge_count
    assert all(u!=v for u,v in zip(b.edge_source,b.edge_target))
    assert a.edge_target!=b.edge_target


def test_two_ply_returns_mate_over_any_float_and_preserves_board():
    b=chess.Board()
    for uci in ("f2f3","e7e5","g2g4"):
        b.push_uci(uci)
    before=b.fen()
    assert choose_two_ply(b,lambda boards:[-1.]*len(boards),2)==chess.Move.from_uci("d8h4")
    assert b.fen()==before


def test_nonterminal_leaves_are_in_root_perspective_and_limited():
    b=chess.Board()
    def eval_(boards):
        assert len(boards)==9
        assert all(x.turn==b.turn for x in boards)
        return [0.]*len(boards)
    assert choose_two_ply(b,eval_,3) in b.legal_moves


def test_value_fast_path_exactly_matches_full_forward():
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from flychess.flynet import FLYNET_FEATURES, FlyNetModel
    graph=generate_flynet_graph(node_count=32,edge_count=100,input_nodes=8,readout_nodes=10,seed=77)
    net=FlyNetModel(graph,steps=3,readout_width=12).eval()
    x=torch.zeros(3,FLYNET_FEATURES)
    with torch.no_grad():
        assert torch.equal(net.module.evaluate_value(x),net.forward(x).value)
