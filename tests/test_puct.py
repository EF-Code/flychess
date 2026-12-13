import unittest

import chess

from flychess.puct import choose_puct


class PuctTests(unittest.TestCase):
    def test_budget_legality_and_board_unchanged(self):
        board = chess.Board()
        start = board.fen()
        move, expanded = choose_puct(board, lambda p: {m:0. for m in p.legal_moves},
                                     lambda p: 0., nodes=8)
        self.assertTrue(board.is_legal(move))
        self.assertEqual(expanded, 8)
        self.assertEqual(board.fen(), start)

    def test_mate_backs_up_as_positive_for_mover(self):
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        mates = set()
        for move in list(board.legal_moves):
            board.push(move)
            if board.is_checkmate():
                mates.add(move)
            board.pop()
        self.assertTrue(mates)
        chosen, _ = choose_puct(board,lambda p:{m:float(m in mates)*10 for m in p.legal_moves},
                                lambda p:0.,nodes=12)
        self.assertIn(chosen,mates)

    def test_rejects_incomplete_priors(self):
        with self.assertRaisesRegex(ValueError,"every legal move"):
            choose_puct(chess.Board(),lambda p:{},lambda p:0.,nodes=2)
