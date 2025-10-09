import torch
import chess
import numpy as np
import torch.nn.functional as F
from typing import List, Tuple, Dict
import torch.nn as nn

def build_move_vocab() -> Tuple[List[str], Dict[str,int], Dict[int,str]]:
    promotions = [None, 'q', 'r', 'b', 'n']
    all_moves = []
    for from_sq in range(64):
        from_coord = chess.square_name(from_sq)
        for to_sq in range(64):
            to_coord = chess.square_name(to_sq)
    
            all_moves.append(f"{from_coord}{to_coord}")

            for p in promotions[1:]:
                all_moves.append(f"{from_coord}{to_coord}{p}")

    all_moves = list(dict.fromkeys(all_moves))
    move2ind = {m:i for i,m in enumerate(all_moves)}
    ind2move = {i:m for m,i in move2ind.items()}
    return all_moves, move2ind, ind2move

all_moves, move2ind, ind2move = build_move_vocab()
vocab = len(all_moves)

class ConvChessBaseline(nn.Module):
    def __init__(self, in_planes=18, vocab_size=vocab, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool = nn.AdaptiveAvgPool2d((1,1))  
        self.fc1 = nn.Linear(128, 256)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(256, vocab_size)
    def forward(self, x):
     
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x)
        return logits

def fen_to_tensor(fen: str, use_device='cpu') -> torch.FloatTensor:
    figure = {
    'P':0,'N':1,'B':2,'R':3,'Q':4,'K':5,
    'p':6,'n':7,'b':8,'r':9,'q':10,'k':11
}
    board = chess.Board(fen)
    planes = np.zeros((18, 8, 8), dtype=np.float32)

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is not None:
            plane_idx = figure[piece.symbol()]
            r = 7 - chess.square_rank(square) 
            c = chess.square_file(square)
            planes[plane_idx, r, c] = 1.0
 
    if board.turn == chess.WHITE:
        planes[12, :, :] = 1.0
    else:
        planes[12, :, :] = 0.0
   
    planes[13, :, :] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    planes[14, :, :] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    planes[15, :, :] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    planes[16, :, :] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
  
    ep = board.ep_square
    if ep is not None:
        r = 7 - chess.square_rank(ep)
        c = chess.square_file(ep)
        planes[17, r, c] = 1.0
    tensor = torch.from_numpy(planes)
    return tensor


def build_legal_mask(batch_fens: List[str], move2idx: Dict[str,int], device='cpu'):
    B = len(batch_fens)
    V = len(move2idx)
    mask = torch.zeros((B, V), dtype=torch.bool)
    for i, fen in enumerate(batch_fens):
        board = chess.Board(fen)
        for mv in board.legal_moves:
            u = mv.uci()
            if u in move2idx:
                mask[i, move2idx[u]] = True
    return mask.to(device)