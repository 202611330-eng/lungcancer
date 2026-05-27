import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# 한글 폰트 설정 (Streamlit 웹 화면에서 matplotlib 한글 깨짐 방지)
plt.rcParams['font.family'] = 'Malgun Gothic' # 윈도우 기준
plt.rcParams['axes.unicode_minus'] = False

# --- [데이터 및 모델 로드] ---
@st.cache_resource
def load_models_and_data():
    model = joblib.load('lung_model.pkl')
    scaler = joblib.load('lung_scaler.pkl')
    df = pd.read_csv('lung.csv')
    return model, scaler, df

try:
    model, scaler, df = load_models_and_data()
except Exception as e:
    st.error(f"파일을 불러오는 중 오류가 발생했습니다: {e}")
    st.stop()

# --- [추가] CSV 파일의 실제 컬럼명 매핑 자동화 ---
# 데이터프레임의 컬럼명에서 공백을 제거하여 혹시 모를 매칭 오류 방지
df.columns = df.columns.str.strip()

# '흡연량'과 '음주량'에 해당하는 실제 컬럼명 찾기
smoke_col = None
alcohol_col = None

for col in df.columns:
    if col in ['흡연량', 'Smokes', 'smoke', 'Smoking']:
        smoke_col = col
    if col in ['음주량', 'Alkhol', 'Alcohol', 'alcohol', 'Drinking']:
        alcohol_col = col

# 만약 자동으로 못 찾았다면, 데이터프레임의 1번째, 3번째 컬럼을 임의로 지정 (기존 입력 순서 기준)
if not smoke_col:
    smoke_col = df.columns[0]
if not alcohol_col:
    alcohol_col = df.columns[2] if len(df.columns) > 2 else df.columns[-1]


# --- Streamlit UI 시작 ---
st.title("🏥 환자 군집(Cluster) 예측 프로그램")

# 디버깅용: 내 CSV 파일 컬럼 구조가 어떻게 생겼는지 웹 화면에 잠시 보여줍니다.
with st.expander("📂 내가 불러온 데이터셋(lung.csv) 구조 확인하기"):
    st.write("실제 컬럼명:", list(df.columns))
    st.dataframe(df.head(3))

st.sidebar.header("📝 환자 데이터 입력")

Smokes = st.sidebar.number_input("흡연량 입력:", min_value=0.0, value=0.0, step=0.1)
AreaQ = st.sidebar.number_input("지역지수 입력:", min_value=0.0, value=0.0, step=0.1)
Alkhol = st.sidebar.number_input("음주량 입력:", min_value=0.0, value=0.0, step=0.1)

# 예측 버튼
if st.sidebar.button("군집 예측하기"):
    
    # 1. 데이터프레임 생성 (모델 학습 당시의 정확한 컬럼명을 사용해야 에러가 안 납니다)
    # 기존 코드의 컬럼명 규격 유지
    new_patient = pd.DataFrame([[Smokes, AreaQ, Alkhol]], columns=['흡연량', '지역지수', '음주량'])

    # 2. 스케일링 및 예측
    new_patient_scaled = scaler.transform(new_patient)
    pred_cluster = model.predict(new_patient_scaled)

    # 3. 결과 출력
    st.subheader("🔮 예측 결과")
    st.success(f"이 환자는 **{pred_cluster[0]}번 군집**에 속합니다.")
    
    # --- 4. 산점도 시각화 ---
    st.subheader("📊 데이터 분포 내 환자 위치")
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 안전하게 찾은 컬럼명으로 그래프 그리기
    cluster_col = 'cluster' if 'cluster' in df.columns else (df.columns[-1] if 'cluster' in df.columns[-1].lower() else None)
    
    if cluster_col:
        scatter = ax.scatter(df[smoke_col], df[alcohol_col], c=df[cluster_col], alpha=0.5, cmap='viridis')
    else:
        scatter = ax.scatter(df[smoke_col], df[alcohol_col], alpha=0.5)
    
    # 새 환자 표시
    ax.scatter(Smokes, Alkhol, c='red', s=300, marker='X', label='새 환자 위치')
    
    ax.set_xlabel(smoke_col)
    ax.set_ylabel(alcohol_col)
    ax.set_title(f'{smoke_col} vs {alcohol_col} 군집 분포')
    ax.legend()
    
    st.pyplot(fig)