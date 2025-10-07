from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import chess
import random  

app = FastAPI()

class FenRequest(BaseModel):
    fen: str

class MoveResponse(BaseModel):
    move: str

@app.post("/predict", response_model=MoveResponse)
async def predict_move(request: FenRequest):
    try:
        board = chess.Board(request.fen)
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise HTTPException(status_code=400, detail="Нет легальных ходов")
        
        predicted_move = random.choice(legal_moves).uci()
        
        return {"move": predicted_move}
    except ValueError:
        raise HTTPException(status_code=400, detail="Неверный FEN")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))