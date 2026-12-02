import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Настройка страницы
st.set_page_config(page_title="Car Price Prediction", layout="wide")

# ==========================================
# 1. ЗАГРУЗКА ДАННЫХ И МОДЕЛИ
# ==========================================
@st.cache_resource
def load_model():
    with open('model.pickle', 'rb') as f:
        return pickle.load(f)

@st.cache_resource
def load_columns():
    with open('columns.pickle', 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    # Это очищенный df_train (с числами вместо "bhp" и т.д.)
    return pd.read_csv('data.csv')

try:
    model = load_model()
    model_columns = load_columns()
    df = load_data()
except Exception as e:
    st.error(f"Ошибка загрузки файлов. Убедитесь, что model.pickle, columns.pickle и data.csv лежат в корне репозитория. Детали: {e}")
    st.stop()

# Список категориальных колонок для get_dummies
cat_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'seats']
target_col = 'selling_price' 

st.title("🚗 Предсказание стоимости автомобиля")
st.markdown("Модель: **Ridge Regression** (обучена с GridSearchCV, `alpha=10`)")

# ==========================================
# 2. БЛОК EDA
# ==========================================
st.header("📊 1. Разведочный анализ данных (EDA)")

tab1, tab2, tab3 = st.tabs(["Распределение цены", "Корреляции", "Мощность и цена"])

with tab1:
    st.subheader("Гистограмма распределения цены")
    fig, ax = plt.subplots(figsize=(10, 5))
    if target_col in df.columns:
        upper_limit = df[target_col].quantile(0.99)
        sns.histplot(df[df[target_col] < upper_limit][target_col], kde=True, ax=ax, color='green')
        ax.set_title("Распределение стоимости (без топ 1% выбросов)")
        st.pyplot(fig)
    else:
        st.warning(f"В data.csv нет колонки {target_col}. График не построен.")

with tab2:
    st.subheader("Тепловая карта корреляций")
    fig, ax = plt.subplots(figsize=(10, 6))
    corr = df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    st.pyplot(fig)

with tab3:
    st.subheader("Зависимость цены от максимальной мощности")
    if 'max_power' in df.columns and target_col in df.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        upper_limit = df[target_col].quantile(0.99)
        sns.scatterplot(data=df[df[target_col] < upper_limit], x='max_power', y=target_col, alpha=0.5, ax=ax)
        st.pyplot(fig)
    else:
        st.warning("Не хватает колонок для построения графика.")

# ==========================================
# 3. БЛОК ПРЕДСКАЗАНИЯ
# ==========================================
st.header("🔮 2. Предсказание стоимости")

def preprocess_input(input_df):
    # 1. One-Hot Encoding
    df_encoded = pd.get_dummies(input_df, columns=cat_cols, drop_first=True)
    # 2. Выравниваем колонки (reindex), чтобы порядок совпадал с X_train_cat
    df_final = df_encoded.reindex(columns=model_columns, fill_value=0)
    # 3. Приводим bool к int (так как Ridge может капризничать с bool)
    df_final = df_final.astype(float)
    return df_final

mode = st.radio("Выберите способ ввода:", ["Ввести вручную", "Загрузить CSV файл"])

if mode == "Ввести вручную":
    st.info("Введите характеристики автомобиля:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        year = st.number_input("Год выпуска", min_value=1980, max_value=2024, value=2015)
        km_driven = st.number_input("Пробег (км)", min_value=0, max_value=1000000, value=50000, step=10000)
        # Берем средние значения из data.csv для ползунков
        mileage = st.number_input("Расход (mileage)", min_value=0.0, max_value=50.0, value=float(df['mileage'].mean()) if 'mileage' in df.columns else 19.0)
        engine = st.number_input("Объем двигателя (engine)", min_value=500.0, max_value=5000.0, value=float(df['engine'].mean()) if 'engine' in df.columns else 1200.0)
        max_power = st.number_input("Мощность (max_power)", min_value=20.0, max_value=500.0, value=float(df['max_power'].mean()) if 'max_power' in df.columns else 80.0)
        
    with col2:
        fuel = st.selectbox("Топливо", df['fuel'].dropna().unique() if 'fuel' in df.columns else ['Diesel', 'Petrol'])
        seller_type = st.selectbox("Тип продавца", df['seller_type'].dropna().unique() if 'seller_type' in df.columns else ['Individual', 'Dealer'])
        transmission = st.selectbox("Коробка передач", df['transmission'].dropna().unique() if 'transmission' in df.columns else ['Manual', 'Automatic'])
        owner = st.selectbox("Владельцы", df['owner'].dropna().unique() if 'owner' in df.columns else ['First Owner', 'Second Owner'])
        seats = st.selectbox("Количество мест", sorted(df['seats'].dropna().unique()) if 'seats' in df.columns else [4, 5, 6, 7])

    if st.button("Рассчитать стоимость", type="primary"):
        input_data = pd.DataFrame([{
            'year': year, 'km_driven': km_driven, 'mileage': mileage,
            'engine': engine, 'max_power': max_power, 'fuel': fuel,
            'seller_type': seller_type, 'transmission': transmission,
            'owner': owner, 'seats': seats
        }])
        
        X_processed = preprocess_input(input_data)
        prediction = model.predict(X_processed)[0]
        
        st.success(f"💰 Предсказанная стоимость: **{prediction:,.2f}**")

else:
    st.info("Загрузите CSV файл с признаками (без колонок 'name' и 'selling_price').")
    uploaded_file = st.file_uploader("Выберите файл", type="csv")
    
    if uploaded_file is not None:
        X_upload = pd.read_csv(uploaded_file)
        
        # Удаляем таргет и name, если они есть
        cols_to_drop = [c for c in ['name', target_col] if c in X_upload.columns]
        if cols_to_drop:
            X_upload = X_upload.drop(columns=cols_to_drop)
            
        try:
            X_processed = preprocess_input(X_upload)
            predictions = model.predict(X_processed)
            
            X_upload['Предсказанная стоимость'] = predictions
            st.dataframe(X_upload)
            
            csv = X_upload.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Скачать результат (CSV)", csv, "predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"Ошибка: {e}. Убедитесь, что колонки совпадают с исходным датасетом.")

# ==========================================
# 4. БЛОК ВИЗУАЛИЗАЦИИ ВЕСОВ
# ==========================================
st.header("⚖️ 3. Веса модели (Коэффициенты)")

if hasattr(model, 'coef_'):
    coefs = model.coef_.ravel()
    
    # Создаем датафрейм
    coef_df = pd.DataFrame({
        'Признак': model_columns,
        'Коэффициент': coefs
    })
    
    # Считаем модуль для сортировки
    coef_df['abs_coef'] = coef_df['Коэффициент'].abs()
    
    # 1. Сортируем для графика (по возрастанию, чтобы самый важный был сверху на графике)
    coef_plot = coef_df.sort_values('abs_coef', ascending=True)
    
    # Строим график
    fig, ax = plt.subplots(figsize=(10, max(5, len(coef_plot) * 0.3)))
    colors = ['green' if c > 0 else 'red' for c in coef_plot['Коэффициент']]
    ax.barh(coef_plot['Признак'], coef_plot['Коэффициент'], color=colors)
    ax.set_xlabel("Значение коэффициента (влияние на цену)")
    ax.set_title("Веса модели Ridge Regression")
    st.pyplot(fig)
    
    # 2. Выводим численные значения в виде таблицы (по убыванию важности)
    st.write("**Таблица коэффициентов:**")
    
    # Сортируем по убыванию модуля, чтобы самые важные были сверху в таблице
    coef_table = coef_df.sort_values('abs_coef', ascending=False).drop(columns='abs_coef')
    
    # Отображаем таблицу, форматируя числа для красоты
    st.dataframe(
        coef_table.style.format({'Коэффициент': '{:,.2f}'}), 
        use_container_width=True
    )
    
    st.write(f"**Свободный член (intercept):** {model.intercept_:,.2f}")

else:
    st.warning("Не удалось найти коэффициенты.")