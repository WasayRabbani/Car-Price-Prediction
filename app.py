import streamlit as st
import pickle
import pandas as pd
import datetime
import numpy as np


pipe = pickle.load(open('pipe.pkl', 'rb'))
df = pickle.load(open('df.pkl', 'rb'))


st.title("Car Price Predictor")

# Input widgets for raw columns only
manufacturer = st.selectbox("Manufacturer", sorted(df['Manufacturer'].unique()))
model = st.selectbox("Model", sorted(df['Model'].unique()))
prod_year = st.number_input("Production Year", min_value=1980, max_value=datetime.datetime.now().year, value=2015)
category = st.selectbox("Category", sorted(df['Category'].unique()))
fuel_type = st.selectbox("Fuel type", sorted(df['Fuel type'].unique()))
mileage = st.number_input("Mileage (km)", min_value=0, max_value=1000000, value=10000)
cylinders = st.selectbox("Cylinders", sorted(df['Cylinders'].astype(str).unique()))

gear_box_type = st.selectbox("Gear box type", sorted(df['Gear box type'].unique()))
drive_wheels = st.selectbox("Drive wheels", sorted(df['Drive wheels'].unique()))
wheel = st.selectbox("Wheel", sorted(df['Wheel'].unique()))
color = st.selectbox("Color", sorted(df['Color'].unique()))
airbags = st.number_input("Airbags", min_value=0, max_value=20, value=6)
engine_volume = st.number_input("Engine volume Num", min_value=0.5, max_value=10.0, value=2.0, format="%.1f")
is_turbo = st.selectbox("Is Turbo", [0, 1])

if st.button("Predict Price"):
    try:
        # Build input dataframe with user values
        input_df = pd.DataFrame({
            'Manufacturer': [manufacturer],
            'Model': [model],
            'Prod. year': [prod_year],
            'Category': [category],
            'Fuel type': [fuel_type],
            'Mileage': [mileage],
            'Cylinders': [cylinders],               # keep as string, per my df
            'Gear box type': [gear_box_type],
            'Drive wheels': [drive_wheels],
            'Wheel': [wheel],
            'Color': [color],
            'Airbags': [int(airbags)],
            'Engine volume Num': [float(engine_volume)],
            'is_Turbo': [int(is_turbo)]
        })

        # Add engineered features exactly as in training

        # Car_Age = current year - Prod. year (int)
        input_df['Car_Age'] = datetime.datetime.now().year - input_df['Prod. year']

        # Luxury_Tier as string: example mapping (adjust based on your data)
        luxury_brands = ['BMW', 'MERCEDES-BENZ', 'PORSCHE', 'LEXUS', 'MASERATI', 'FERRARI']
        input_df['Luxury_Tier'] = input_df['Manufacturer'].apply(lambda x: '1' if x in luxury_brands else '0')  # string type as per your df

        # Color_Rate mapping as strings (adjust or extend as per your training)
        color_rate_map = {
            'average': '2', 'cheap': '1'
        }
        input_df['Color_Rate'] = input_df['Color'].map(color_rate_map).fillna('0')

        # Levy as string '0' (adjust if you have a formula)
        input_df['Levy'] = '0'

        # Reorder columns exactly as your training DataFrame expects
        input_df = input_df[
            ['Levy', 'Manufacturer', 'Model', 'Prod. year', 'Category', 'Fuel type',
             'Mileage', 'Cylinders', 'Gear box type', 'Drive wheels', 'Wheel', 'Color',
             'Airbags', 'Luxury_Tier', 'Car_Age', 'Engine volume Num', 'is_Turbo', 'Color_Rate']
        ]

        # Show input types for debug (remove in production)
        st.write(input_df.dtypes)
        st.write(input_df)

        # Predict price
        prediction = np.exp(pipe.predict(input_df)[0])

        st.success(f"Predicted Price: USD {prediction:,.2f}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
