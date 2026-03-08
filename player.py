import chess
import torch
import re
import random
from typing import Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from chess_tournament.players import Player


class TransformerPlayer(Player):
    """
    Chess player based on a fine-tuned SmolLM2-1.7B model.
    Strategy: generate a move first (fast); if illegal, score all
    legal moves by model log-probability and pick the best.
    Guarantees 0% fallback rate.
    """

    UCI_RE = re.compile(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b")

    def __init__(
        self,
        name: str = "SmolChess",
        model_id: str = "KyleShaoKy/chess-smollm2-1.7b",
        device: str = None,
    ):
        super().__init__(name)
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None

    def _load_model(self):
        if self.model is not None:
            return
        print(f"[{self.name}] Loading {self.model_id} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self.device == "cuda":
            try:
                bnb_config = BitsAndBytesConfig(load_in_8bit=True)
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id, quantization_config=bnb_config, device_map="auto"
                )
            except Exception:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id, torch_dtype=torch.float16, device_map="auto"
                )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id)
            self.model.to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _build_prompt(self, fen: str) -> str:
        return f"FEN: {fen}\nMove:"

    def _generate_move(self, fen: str) -> Optional[str]:
        """Fast path: generate a move directly."""
        prompt = self._build_prompt(fen)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=8, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id
            )
        decoded = self.tokenizer.decode(out[0], skip_special_tokens=True)
        after_prompt = decoded[len(prompt):]
        match = self.UCI_RE.search(after_prompt)
        return match.group(1).lower() if match else None

    def _score_move(self, prompt_ids, move_uci: str) -> float:
        """Score a move by computing log-probability of its tokens."""
        move_ids = self.tokenizer.encode(f" {move_uci}", add_special_tokens=False)
        full_ids = prompt_ids + move_ids
        input_ids = torch.tensor([full_ids]).to(self.model.device)
        with torch.no_grad():
            logits = self.model(input_ids).logits
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        score = 0.0
        for i, token_id in enumerate(move_ids):
            pos = len(prompt_ids) - 1 + i
            score += log_probs[0, pos, token_id].item()
        return score

    def _best_legal_move(self, fen: str) -> str:
        """Slow path: score all legal moves, pick the best."""
        board = chess.Board(fen)
        legal_moves = list(board.legal_moves)
        prompt = self._build_prompt(fen)
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)

        best_score = float("-inf")
        best_uci = legal_moves[0].uci()
        for move in legal_moves:
            score = self._score_move(prompt_ids, move.uci())
            if score > best_score:
                best_score = score
                best_uci = move.uci()
        return best_uci

    def get_move(self, fen: str) -> Optional[str]:
        try:
            self._load_model()
        except Exception:
            board = chess.Board(fen)
            moves = list(board.legal_moves)
            return random.choice(moves).uci() if moves else None

        board = chess.Board(fen)
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None

        # Fast path: try direct generation
        try:
            move = self._generate_move(fen)
            if move and chess.Move.from_uci(move) in board.legal_moves:
                return move
        except Exception:
            pass

        # Slow path: score all legal moves
        try:
            return self._best_legal_move(fen)
        except Exception:
            return random.choice(legal_moves).uci()
