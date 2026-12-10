from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
from random import Random

import chess
import pytest


def load(name):
    p=Path(__file__).resolve().parents[1]/"scripts"/f"{name}.py"
    spec=spec_from_file_location(name,p)
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_game_sampler_covers_early_and_late_without_duplicates():
    pytest.importorskip("zstandard")
    m=load("label_lichess_positions")
    plies=m.sample_plies(111,8,Random(51))
    assert len(plies)==8 and min(plies)>=18 and max(plies)<=111
    assert any(x<42 for x in plies) and any(x>=94 for x in plies)
    assert plies==m.sample_plies(111,8,Random(51))


def test_material_prior_flips_with_turn():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("numpy")
    m=load("run_lichess_value_study")
    board=chess.Board("4k3/8/8/8/8/8/7Q/4K3 w - - 0 1")
    alt=board.copy()
    alt.turn=chess.BLACK
    vals=m.material_base(m.encode([board,alt])).tolist()
    assert vals==[2.25,-2.25]


def test_equal_material_pairs_exclude_material_changes():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("numpy")
    import sys
    script_dir=str(Path(__file__).resolve().parents[1]/"scripts")
    sys.path.insert(0,script_dir)
    try:
        m=load("audit_equal_material")
        board=chess.Board("6k1/8/8/8/3p4/2P5/8/6K1 w - - 0 1")
        row={"fen":board.fen(),"game":1,"ply":board.ply(),
             "candidates":[{"uci":"c3d4","wdl_permille":[1000,0,0]},
                           {"uci":"g1f2","wdl_permille":[750,0,250]},
                           {"uci":"g1f1","wdl_permille":[400,0,600]}]}
        [rec]=m.find_pairs([row])
        assert rec[3:5]==("g1f2","g1f1") and m.inventory(rec[-2])==m.inventory(rec[-1])
    finally:
        sys.path.remove(script_dir)
