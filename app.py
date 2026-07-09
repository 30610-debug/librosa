import streamlit as st
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import tempfile
import os

st.set_page_config(page_title="음원 분석기 (BPM & 코드 유추)", layout="wide")

st.title("🎵 음원 기초 분석기 (BPM 및 화성 시각화)")
st.write("MP3 또는 WAV 파일을 올리면 곡의 템포(BPM)와 코드를 유추할 수 있는 크로마그램(Chromagram)을 보여줍니다.")

# 오디오 파일 업로드
uploaded_file = st.file_uploader("오디오 파일을 업로드하세요 (MP3, WAV)", type=['mp3', 'wav'])

if uploaded_file is not None:
    # 파일을 임시로 저장 (librosa에서 읽기 위함)
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    st.audio(uploaded_file, format='audio/mp3')

    with st.spinner("오디오를 분석하는 중입니다... (곡 길이에 따라 시간이 걸릴 수 있습니다)"):
        try:
            # 1. 오디오 로드 (성능을 위해 sr=22050으로 로드)
            y, sr = librosa.load(tmp_file_path, sr=22050)

            # 2. BPM(Tempo) 추출
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            st.success("분석 완료!")
            
            # 배열이 반환될 경우 첫 번째 값을 가져옴 (librosa 버전에 따른 차이 방지)
            bpm_value = tempo[0] if isinstance(tempo, np.ndarray) else tempo
            st.subheader(f"⏱️ 추정 템포 (BPM): **{round(bpm_value, 1)}**")

            st.divider()

            # 3. 크로마그램 (화성/코드 분석 시각화)
            st.subheader("🎹 크로마그램 (화성 분포도)")
            st.write("시간 흐름에 따라 어떤 음계(C, C#, D...)가 강하게 연주되고 있는지 보여줍니다. 이를 통해 코드를 유추할 수 있습니다.")
            
            chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
            
            fig, ax = plt.subplots(figsize=(10, 4))
            img = librosa.display.specshow(chroma, y_axis='chroma', x_axis='time', ax=ax, cmap='coolwarm')
            fig.colorbar(img, ax=ax)
            ax.set_title('Chromagram')
            
            # Streamlit에 그래프 출력
            st.pyplot(fig)

        except Exception as e:
            st.error(f"오디오 분석 중 오류가 발생했습니다: {e}")
            st.info("MP3 처리 오류일 경우, WAV 파일로 변환하여 다시 시도해 보세요.")
        finally:
            # 임시 파일 삭제
            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)
