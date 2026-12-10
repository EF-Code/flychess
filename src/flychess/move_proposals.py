"""Color-relative action features available without a teacher or a neural board value."""
from __future__ import annotations

import chess

from .arena import VALUES


def center(sq):
    return 1. - (abs(chess.square_file(sq)-3.5)+abs(chess.square_rank(sq)-3.5))/7.


def distance(a,b):
    return chess.square_distance(a,b)/7.


def piece_indicators(piece):
    return [float(piece == p) for p in chess.PIECE_TYPES]


def evaluate_features(board):
    """Return sorted legal moves, per-move features and mate flags; keep the board intact."""
    color = board.turn
    foe = not color
    attack_values = {**VALUES, chess.KING: 1300, None: 0}
    rank = lambda sq: chess.square_rank(sq) if color else 7-chess.square_rank(sq)
    own_king = board.king(color)
    enemy_king = board.king(foe)
    if own_king is None or enemy_king is None:
        raise ValueError("positions require two kings")
    before_check = board.is_check()
    phase = min(len(board.piece_map()),32)/32.
    legal = sorted(board.legal_moves,key=chess.Move.uci)
    features = []
    mates = []
    for m in legal:
        a,b = m.from_square,m.to_square
        mover = board.piece_type_at(a)
        capture = board.is_capture(m)
        ep = board.is_en_passant(m)
        victim = chess.PAWN if ep else board.piece_type_at(b)
        castle = board.is_castling(m)
        before_enemy = board.attackers_mask(foe,a).bit_count()
        before_own = board.attackers_mask(color,a).bit_count()
        before_mobility = (board.attacks_mask(a) & ~board.occupied_co[color]).bit_count()
        board.push(m)
        try:
            after_enemy = board.attackers_mask(foe,b)
            after_own = board.attackers_mask(color,b)
            check = board.is_check()
            mate = check and board.is_checkmate()
            attack = board.attacks_mask(b)
            after_mobility = (attack & ~board.occupied_co[color]).bit_count()
            threats = [attack_values[board.piece_type_at(s)]
                       for s in chess.scan_forward(attack & board.occupied_co[foe])]
            least_attacker = min((attack_values[board.piece_type_at(s)] for s in chess.scan_forward(after_enemy)),
                                 default=0)
            moved_value = attack_values[m.promotion or mover]
        finally:
            board.pop()
        body = [
            float(capture),float(check),float(castle),float(ep),float(before_check),phase,
            min(board.ply(),160)/160.,
            rank(a)/7.,rank(b)/7.,(rank(b)-rank(a))/7.,
            abs(chess.square_file(a)-3.5)/3.5,abs(chess.square_file(b)-3.5)/3.5,
            center(a),center(b),center(b)-center(a),distance(a,b),
            distance(a,own_king),distance(b,own_king),distance(a,enemy_king),distance(b,enemy_king),
            min(before_enemy,4)/4.,min(before_own,4)/4.,
            min(after_enemy.bit_count(),4)/4.,min(after_own.bit_count(),4)/4.,
            float(bool(after_enemy) and not after_own),
            before_mobility/27.,after_mobility/27.,(after_mobility-before_mobility)/27.,
            max(threats,default=0)/1300.,min(len(threats),8)/8.,
            least_attacker/1300.,moved_value/1300.,
            max(moved_value-least_attacker,0)/1300. if after_enemy else 0.,
            VALUES.get(victim,0)/900.,VALUES.get(m.promotion,0)/900.,
        ]
        features.append(body+piece_indicators(mover)+piece_indicators(victim)+piece_indicators(m.promotion))
        mates.append(mate)
    return legal, features, mates


FEATURES = 53


def shortlist(legal, mates, scores, width=4):
    """Rank all legal moves; mate-in-one takes precedence over learned scores."""
    if not len(legal) == len(mates) == len(scores) or width < 1:
        raise ValueError("unaligned proposal batch or invalid width")
    order = sorted(range(len(legal)),key=lambda i:(mates[i],scores[i],legal[i].uci()),reverse=True)
    return [legal[i] for i in order[:width]]


def handmade(row):
    """A fixed positional control using the same untrained input features."""
    capture, check, castle = row[:3]
    center_gain, attacked, hanging = row[14], row[22], row[24]
    mobility_gain, cheap_attacker, moved = row[27], row[30], row[31]
    victim, promotion = row[33:35]
    material_gain = 5*victim + promotion
    risk = hanging * moved + (attacked > 0)*max(moved-cheap_attacker,0)*.5
    return material_gain - 5*risk + .55*center_gain + .55*mobility_gain + .30*castle + .15*check
