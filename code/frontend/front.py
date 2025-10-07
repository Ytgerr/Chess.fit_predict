import streamlit as st
import chess
import chess.svg
import requests  

st.title("DEMO: Шахматная доска + Предсказание ходов")

default_fen = "7k/5p1p/p2p1Pr1/1p4pQ/8/P1P5/2pr3P/2R2K2 w - - 0 1"
fen_input = st.text_input("Введите FEN:", value=default_fen)

try:
    board = chess.Board(fen_input)
    if 'board' not in st.session_state or st.session_state.fen != fen_input:
        st.session_state.board = board
        st.session_state.fen = fen_input
except ValueError as e:
    st.error(f"Неверный FEN: {e}")
    st.stop()

board = st.session_state.board
svg = chess.svg.board(board=board, size=400)
st.markdown(f'<div style="display: flex; justify-content: center;">{svg}</div>', unsafe_allow_html=True)

st.write(f"Текущий FEN: {board.fen()}")

if st.button("Предсказать ход"):
    try:
        response = requests.post("http://api:8000/predict", json={"fen": board.fen()})
        response.raise_for_status() 
        data = response.json()
        predicted_move = data["move"]
        
        st.write(f"Модель предсказывает ход: {predicted_move}")

        board.push_uci(predicted_move)
        st.session_state.board = board
        st.session_state.fen = board.fen()

        new_svg = chess.svg.board(board=board, size=400)
        st.markdown(f'<div style="display: flex; justify-content: center;">{new_svg}</div>', unsafe_allow_html=True)
        st.write(f"Новая позиция после хода: {board.fen()}")
    except requests.exceptions.RequestException as e:
        st.error(f"Ошибка связи с backend: {e}")
    except Exception as e:
        st.error(f"Ошибка: {e}")

if st.button("Сбросить доску"):
    st.session_state.board = chess.Board(fen_input)
    st.session_state.fen = fen_input