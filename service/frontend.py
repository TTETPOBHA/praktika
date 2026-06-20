import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import requests
import os
import io

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="SatCom AI Controller",
    page_icon="🛰️",
    layout="wide"
)

st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/e/e0/Mtuci_logo.svg", width=120)
st.sidebar.title("Производственная практика")


app_mode = st.sidebar.radio("Выберите раздел:", ["Классификатор помех", "Аналитика PostgreSQL"])

if app_mode == "Классификатор помех":
    st.header("🛰️ Интеллектуальный классификатор помех спутниковой связи")
    st.write("Загрузите бинарный файл спектрограммы в формате `.npy` (64x64) или сгенерируйте случайный тестовый пример.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Подготовка спектрограммы")
        uploaded_file = st.file_uploader("Загрузить файл спектрограммы (.npy):", type=["npy"])
        
        generate_random = st.button("Сгенерировать случайную помеху для теста")

        spectrogram_data = None
        filename = "uploaded_file.npy"

        if generate_random:
            img_size = 64
            label_idx = np.random.randint(0, 5)
            classes_map = {0: 'Без помех (AWGN)', 1: 'Прицельная помеха', 2: 'Заградительная помеха', 3: 'Свипирующая помеха', 4: 'Импульсная помеха'}
            st.info(f"Сгенерирован паттерн класса: **{classes_map[label_idx]}**")
            
            spectrogram_data = np.random.normal(0, 0.2, (img_size, img_size)).astype(np.float32)
            if label_idx == 1:
                spectrogram_data[img_size//2, :] += 5.0
            elif label_idx == 2:
                spectrogram_data += np.random.normal(3.0, 1.0, (img_size, img_size)).astype(np.float32)
            elif label_idx == 3:
                for x in range(img_size):
                    spectrogram_data[x, min(x, img_size-1)] += 4.0
            elif label_idx == 4:
                spectrogram_data[:, img_size//4] += 6.0
                spectrogram_data[:, 3*img_size//4] += 6.0
            
            filename = f"random_jamming_class_{label_idx}.npy"

        elif uploaded_file is not None:
            try:
                spectrogram_data = np.load(io.BytesIO(uploaded_file.read())).astype(np.float32)
                filename = uploaded_file.name
            except Exception as e:
                st.error(f"Ошибка чтения файла: {e}")

        if spectrogram_data is not None:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            im = ax.imshow(spectrogram_data, cmap='magma', aspect='auto')
            plt.colorbar(im, ax=ax)
            ax.set_title("Спектрограмма входного сигнала", fontsize=10)
            ax.tick_params(labelsize=8)
            st.pyplot(fig)
            plt.close()

    with col2:
        st.subheader("2. Анализ и распознавание ИИ")
        
        if spectrogram_data is not None:
            buffer = io.BytesIO()
            np.save(buffer, spectrogram_data)
            buffer.seek(0)
            
            with st.spinner("Модель анализирует радиоэфир..."):
                try:
                    response = requests.post(
                        f"{BACKEND_URL}/predict",
                        files={"file": (filename, buffer, "application/octet-stream")}
                    )
                    
                    if response.status_code == 200:
                        res_json = response.json()
                        st.success("Анализ завершен успешно!")
                        st.metric("Обнаруженный класс помехи", res_json["predicted_class"].upper())
                        
                        confidence = res_json["confidence"]
                        st.write(f"Уверенность нейросети: **{confidence*100:.2f}%**")
                        st.progress(confidence)
                        st.info(f"Задержка обработки кадра (Latency): **{res_json['latency_ms']:.2f} мс**")
                    else:
                        st.error(f"Ошибка бэкенда: {response.text}")
                except Exception as e:
                    st.error(f"Не удалось связаться с API-сервисом: {e}")
        else:
            st.warning("Ожидание подготовки данных. Сгенерируйте или загрузите спектрограмму слева.")

elif app_mode == "Аналитика PostgreSQL":
    st.header("📊 Аналитический дашборд базы данных PostgreSQL")
    st.write("Выгрузка статистики работы контроллера в реальном времени из реляционной СУБД.")

    try:
        response = requests.get(f"{BACKEND_URL}/stats")
        if response.status_code == 200:
            stats = response.json()
            
            m1, m2 = st.columns(2)
            m1.metric("Всего обработано запросов в БД", stats["total_requests_logged"])
            m2.metric("Средняя задержка инференса (latency)", f"{stats['average_latency_ms']} мс")
            
            dist = stats["class_distribution_stats"]
            if dist:
                st.subheader("Распределение зафиксированных помех:")
                
                chart_data = pd.DataFrame(list(dist.items()), columns=["Класс помехи", "Количество инцидентов"])
                chart_data = chart_data.set_index("Класс помехи")
                
                st.bar_chart(chart_data, height=280)
            else:
                st.info("База данных истории в данный момент пуста. Сделайте несколько предсказаний.")
                
            st.markdown("---")
            st.subheader("Управление базой данных")
            if st.button("🧹 Очистить историю базы данных PostgreSQL", type="primary"):
                try:
                    clear_resp = requests.post(f"{BACKEND_URL}/clear-stats")
                    if clear_resp.status_code == 200:
                        st.success("База данных успешно очищена!")
                        st.rerun()
                    else:
                        st.error(f"Не удалось очистить БД: {clear_resp.text}")
                except Exception as e:
                    st.error(f"Ошибка соединения с БД: {e}")
                    
        else:
            st.error("Ошибка при чтении статистики.")
    except Exception as e:
        st.error(f"Не удалось связаться с базой данных через API: {e}")