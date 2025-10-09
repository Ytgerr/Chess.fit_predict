from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import torch.nn.functional as F
import chess
import numpy as np

from utils import ConvChessBaseline, fen_to_tensor, build_legal_mask, move2ind, ind2move, vocab

app = FastAPI(title="Chess CNN Predictor")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "models/simple_CNN/cnn_baseline.pt"

model = ConvChessBaseline(in_planes=18, vocab_size=vocab)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

class FenRequest(BaseModel):
    fen: str

class MoveResponse(BaseModel):
    move: str
    
@app.post("/predict", response_model=MoveResponse)
async def predict_move(request: FenRequest):
    try:
        fen = request.fen
        board = chess.Board(fen)

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise HTTPException(status_code=400, detail="Нет легальных ходов")

        x = fen_to_tensor(fen).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(x)
            mask = build_legal_mask([fen], move2ind, device=device)
            logits = logits.masked_fill(~mask, -1e9)
            probs = F.softmax(logits, dim=-1).squeeze().cpu().numpy()

        legal_indices = np.where(mask.squeeze().cpu().numpy())[0]
        probs = probs / (probs.sum() + 1e-8)
        best_idx = legal_indices[np.argmax(probs[legal_indices])]
        best_move = ind2move[best_idx]

        return {"move": best_move}

    except ValueError:
        raise HTTPException(status_code=400, detail="Неверный FEN")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
