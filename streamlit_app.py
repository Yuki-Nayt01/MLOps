import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure


st.set_page_config(page_title='Анализ предсказаний Airbnb', layout='wide')
st.title('Анализ предсказаний Airbnb')
st.caption('Загрузите CSV с `predicted_price`.')

baseline_col, new_col = st.columns(2)
baseline_file = baseline_col.file_uploader('Базовая выборка', type='csv', key='baseline')
new_file = new_col.file_uploader('Новая выборка', type='csv', key='new')

samples = {}
for name, file in [('Базовая', baseline_file), ('Новая', new_file)]:
    if file is None:
        continue

    try:
        data = pd.read_csv(file, dtype={'predicted_price': 'string'})
    except (UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
        st.error(f'{name}: не удалось прочитать CSV. Проверьте файл.')
        continue

    if data.empty or 'predicted_price' not in data.columns:
        st.error(f'{name}: в CSV должны быть колонка predicted_price и хотя бы одна строка.')
        continue

    prices = pd.to_numeric(data['predicted_price'], errors='coerce').astype(float)
    if not np.isfinite(prices).all():
        st.error(f'{name}: в колонке predicted_price должны быть действительные числа без пропусков.')
        continue

    samples[name] = prices

if not samples:
    st.stop()

st.subheader('Статистика предсказаний')
summary = pd.DataFrame(samples).describe().T
summary['count'] = summary['count'].astype(int)
summary = summary.rename(columns={
    'count': 'Объектов',
    'mean': 'Среднее',
    'std': 'Ст. отклонение',
    'min': 'Минимум',
    '25%': '25-й перцентиль',
    '50%': 'Медиана',
    '75%': '75-й перцентиль',
    'max': 'Максимум',
})
st.dataframe(summary.round(2), width='stretch')

hist_col, box_col = st.columns(2)

with hist_col:
    st.subheader('Распределение цен')
    fig = Figure(figsize=(8, 4))
    ax = fig.subplots()
    for name, prices in samples.items():
        ax.hist(prices, bins=30, alpha=0.6, label=name)
    ax.set_xlabel('predicted_price')
    ax.set_ylabel('Число объектов')
    ax.legend()
    st.pyplot(fig)

with box_col:
    st.subheader('Медиана и разброс цен')
    box = Figure(figsize=(5, 3), layout='constrained')
    ax = box.subplots()
    ax.boxplot(list(samples.values()), tick_labels=list(samples))
    ax.set_ylabel('Предсказанная цена за ночь')
    st.pyplot(box)
    st.caption('Границы коробки — 25-й и 75-й перцентили, линия внутри — медиана.')
