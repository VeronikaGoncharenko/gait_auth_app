import streamlit as st
import os
import sys
import tempfile
import cv2
import numpy as np
import torch
import re
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode

# ------------------------------------------------------------
# 1. Добавляем путь к исходникам GaitGraph
#    Убедитесь, что папка с кодом называется GaitGraph-main
# ------------------------------------------------------------
GAITGRAPH_SRC = os.path.join(os.path.dirname(__file__), "GaitGraph-main", "src")
if os.path.exists(GAITGRAPH_SRC):
    if GAITGRAPH_SRC not in sys.path:
        sys.path.insert(0, GAITGRAPH_SRC)
else:
    st.error("Папка GaitGraph-main не найдена. Проверьте структуру репозитория.")
    st.stop()

# ------------------------------------------------------------
# 2. Импорт MediaPipe (должен работать в Python 3.10 на облаке)
# ------------------------------------------------------------
import mediapipe as mp
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)

# ------------------------------------------------------------
# 3. Настройки страницы
# ------------------------------------------------------------
st.set_page_config(page_title="Аутентификация по походке", layout="centered")
st.title("Система биометрической аутентификации по походке")
st.markdown("Регистрация и вход с использованием модели GaitGraph")

# ------------------------------------------------------------
# 4. Параметры и константы
# ------------------------------------------------------------
USERS_DIR = "users"
MODEL_PATH = "ckpt_epoch_best.pth"   # файл модели должен быть в репозитории
os.makedirs(USERS_DIR, exist_ok=True)

# ------------------------------------------------------------
# 5. Загрузка модели GaitGraph (кешируется)
# ------------------------------------------------------------
@st.cache_resource
def load_gaitgraph_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model = checkpoint['model']
    model.eval()
    return model, device

# ------------------------------------------------------------
# 6. Функции извлечения скелета и получения эмбеддинга
# ------------------------------------------------------------
def extract_skeleton_from_video(video_path, max_frames=300):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while cap.isOpened() and len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            # Берём 17 ключевых точек (COCO). Здесь нужно точное сопоставление.
            # Для демо используем первые 17 (позже можно уточнить)
            coords = [[lm.x, lm.y, lm.visibility] for lm in landmarks[:17]]
            frames.append(coords)
        else:
            pass
    cap.release()
    if len(frames) == 0:
        return None
    return np.array(frames)

def get_embedding(skeleton_seq, model, device):
    n_frames = skeleton_seq.shape[0]
    flat = skeleton_seq.reshape(n_frames, -1)               # (n_frames, 51)
    input_tensor = torch.tensor(flat, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = model(input_tensor)
    return embedding.cpu().numpy().flatten()

# ------------------------------------------------------------
# 7. Работа с эмбеддингами пользователей
# ------------------------------------------------------------
def save_user_embedding(username, embedding):
    user_folder = os.path.join(USERS_DIR, username)
    os.makedirs(user_folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(user_folder, f"embedding_{timestamp}.npy")
    np.save(path, embedding)
    return path

def load_user_embedding(username):
    user_folder = os.path.join(USERS_DIR, username)
    if not os.path.exists(user_folder):
        return None
    emb_files = [f for f in os.listdir(user_folder) if f.startswith("embedding_")]
    if not emb_files:
        return None
    latest = sorted(emb_files)[-1]
    return np.load(os.path.join(user_folder, latest))

def authenticate_embedding(new_emb, ref_emb, threshold=0.7):
    sim = cosine_similarity(new_emb.reshape(1, -1), ref_emb.reshape(1, -1))[0][0]
    dist = 1 - sim
    if dist < threshold:
        return True, dist
    else:
        return False, dist

def validate_username(name):
    if not re.match(r'^[A-Za-z0-9-]+$', name):
        return False, "Имя содержит недопустимые символы. Разрешены только латиница, цифры и дефис."
    if name.startswith('-') or name.endswith('-'):
        return False, "Дефис не может быть в начале или конце имени."
    if '--' in name:
        return False, "Нельзя использовать два дефиса подряд."
    if name.isdigit():
        return False, "Имя не может состоять только из цифр."
    return True, ""

# ------------------------------------------------------------
# 8. Класс для захвата видео с камеры
# ------------------------------------------------------------
class VideoRecorder(VideoTransformerBase):
    def __init__(self):
        self.frames = []
        self.recording = False

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        if self.recording:
            self.frames.append(img.copy())
        return img

# ------------------------------------------------------------
# 9. Загрузка модели при старте
# ------------------------------------------------------------
if 'model' not in st.session_state:
    with st.spinner("Загрузка модели GaitGraph..."):
        model, device = load_gaitgraph_model()
        st.session_state.model = model
        st.session_state.device = device
        st.success("Модель загружена!")

# ------------------------------------------------------------
# 10. Интерфейс
# ------------------------------------------------------------
tab1, tab2 = st.tabs(["Регистрация", "Аутентификация"])

with tab1:
    st.header("Регистрация нового пользователя")
    reg_username = st.text_input("Имя пользователя", key="reg_user")
    
    st.info("Запись с камеры. Нажмите 'Начать запись', пройдите перед камерой (3-5 секунд), затем 'Остановить' и зарегистрируйтесь.")
    
    ctx_reg = webrtc_streamer(
        key="reg-camera",
        mode=WebRtcMode.SENDRECV,
        video_transformer_factory=VideoRecorder,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    
    if ctx_reg.video_transformer:
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Начать запись", key="reg_start"):
                ctx_reg.video_transformer.recording = True
                st.session_state.reg_frames = []
        with col2:
            if st.button("Остановить запись", key="reg_stop"):
                ctx_reg.video_transformer.recording = False
                if ctx_reg.video_transformer.frames:
                    st.session_state.reg_frames = ctx_reg.video_transformer.frames.copy()
                    ctx_reg.video_transformer.frames = []
                    st.success(f"Записано {len(st.session_state.reg_frames)} кадров")
                else:
                    st.warning("Нет записанных кадров")
    
    if st.button("Зарегистрироваться"):
        if not reg_username:
            st.error("Введите имя пользователя.")
        elif 'reg_frames' not in st.session_state or len(st.session_state.reg_frames) == 0:
            st.error("Сначала запишите видео с камеры.")
        else:
            valid, msg = validate_username(reg_username)
            if not valid:
                st.error(msg)
            else:
                # Сохраняем видео во временный файл
                temp_dir = tempfile.mkdtemp()
                temp_video = os.path.join(temp_dir, "capture.mp4")
                out = cv2.VideoWriter(temp_video, cv2.VideoWriter_fourcc(*'mp4v'), 20.0,
                                      (st.session_state.reg_frames[0].shape[1], st.session_state.reg_frames[0].shape[0]))
                for frame in st.session_state.reg_frames:
                    out.write(frame)
                out.release()
                
                with st.spinner("Обработка видео..."):
                    skeleton_seq = extract_skeleton_from_video(temp_video)
                    if skeleton_seq is None:
                        st.error("Не удалось извлечь скелет. Попробуйте ещё раз.")
                    else:
                        emb = get_embedding(skeleton_seq,
                                            st.session_state.model,
                                            st.session_state.device)
                        save_user_embedding(reg_username, emb)
                        st.success(f"Пользователь **{reg_username}** успешно зарегистрирован!")
                        # Очищаем записанные кадры
                        del st.session_state.reg_frames

with tab2:
    st.header("Аутентификация")
    auth_username = st.text_input("Имя пользователя", key="auth_user")
    
    st.info("Запись с камеры. Нажмите 'Начать запись', пройдите перед камерой, затем 'Остановить' и войдите.")
    
    ctx_auth = webrtc_streamer(
        key="auth-camera",
        mode=WebRtcMode.SENDRECV,
        video_transformer_factory=VideoRecorder,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    
    if ctx_auth.video_transformer:
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Начать запись", key="auth_start"):
                ctx_auth.video_transformer.recording = True
                st.session_state.auth_frames = []
        with col2:
            if st.button("Остановить запись", key="auth_stop"):
                ctx_auth.video_transformer.recording = False
                if ctx_auth.video_transformer.frames:
                    st.session_state.auth_frames = ctx_auth.video_transformer.frames.copy()
                    ctx_auth.video_transformer.frames = []
                    st.success(f"Записано {len(st.session_state.auth_frames)} кадров")
                else:
                    st.warning("Нет записанных кадров")
    
    if st.button("Войти"):
        if not auth_username:
            st.error("Введите имя пользователя.")
        elif 'auth_frames' not in st.session_state or len(st.session_state.auth_frames) == 0:
            st.error("Сначала запишите видео с камеры.")
        else:
            ref_emb = load_user_embedding(auth_username)
            if ref_emb is None:
                st.error("Пользователь не найден. Сначала зарегистрируйтесь.")
            else:
                temp_dir = tempfile.mkdtemp()
                temp_video = os.path.join(temp_dir, "capture.mp4")
                out = cv2.VideoWriter(temp_video, cv2.VideoWriter_fourcc(*'mp4v'), 20.0,
                                      (st.session_state.auth_frames[0].shape[1], st.session_state.auth_frames[0].shape[0]))
                for frame in st.session_state.auth_frames:
                    out.write(frame)
                out.release()
                
                with st.spinner("Обработка видео..."):
                    skeleton_seq = extract_skeleton_from_video(temp_video)
                    if skeleton_seq is None:
                        st.error("Не удалось извлечь скелет.")
                    else:
                        new_emb = get_embedding(skeleton_seq,
                                                st.session_state.model,
                                                st.session_state.device)
                        success, distance = authenticate_embedding(new_emb, ref_emb, threshold=0.7)
                        if success:
                            st.success(f"Доступ разрешён! (расстояние = {distance:.4f})")
                        else:
                            st.error(f"Доступ запрещён! (расстояние = {distance:.4f})")
                        del st.session_state.auth_frames

