import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# page setup
st.set_page_config(layout="wide")

# load data
df = pd.read_csv("SuperMarket Analysis.csv")

# clean data
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# date and time processing
df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.month
df['Hour'] = pd.to_datetime(df['Time']).dt.hour

# machine learning preparation
df_ml = df.copy()
df_ml = pd.get_dummies(df_ml, columns=['City','Product line','Payment','Gender','Customer type'])

# features and target
X = df_ml[['Unit price','Quantity','Month','Hour'] +
          [col for col in df_ml.columns if 'City_' in col or 'Product line_' in col or 'Payment_' in col]]
y = df_ml['Sales']

# train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# model training
model = RandomForestRegressor()
model.fit(X_train, y_train)

# prediction
pred = model.predict(X_test)

# title
st.title("Smart Retail Intelligence Dashboard")

# sidebar filters
city = st.sidebar.selectbox("Select City", df['City'].unique())
product = st.sidebar.selectbox("Select Product", df['Product line'].unique())
payment = st.sidebar.selectbox("Select Payment", df['Payment'].unique())

# filter data
filtered = df[(df['City'] == city) & (df['Product line'] == product)]

# show data
st.subheader("Filtered Data")
st.write(filtered.head())

# monthly sales
st.subheader("Monthly Sales Trend")
monthly = filtered.groupby('Month')['Sales'].sum()

fig, ax = plt.subplots()
monthly.plot(ax=ax)
st.pyplot(fig)

# sales by city
st.subheader("Sales by City")
fig, ax = plt.subplots()
df.groupby('City')['Sales'].sum().plot(kind='bar', ax=ax)
st.pyplot(fig)

# sales by city for selected product
st.subheader("Sales by City (Filtered Product)")
fig, ax = plt.subplots()
df[df['Product line'] == product].groupby('City')['Sales'].sum().plot(kind='bar', ax=ax)
st.pyplot(fig)

# heatmap
st.subheader("Sales Heatmap")
pivot = df.pivot_table(values='Sales', index='City', columns='Month')

fig, ax = plt.subplots()
cax = ax.imshow(pivot, aspect='auto')
fig.colorbar(cax)
st.pyplot(fig)

# payment methods
st.subheader("Payment Methods (Overall)")
fig, ax = plt.subplots()
df['Payment'].value_counts().plot(kind='bar', ax=ax)
st.pyplot(fig)

# payment pie chart
st.subheader("Payment Distribution (Filtered)")
payment_filtered = df[(df['City'] == city) & (df['Product line'] == product)]['Payment'].value_counts()

fig, ax = plt.subplots()
payment_filtered.plot(kind='pie', autopct='%1.1f%%', ax=ax)
st.pyplot(fig)

# gender spending overall
st.subheader("Gender Spending (Overall)")
fig, ax = plt.subplots()
df.groupby('Gender')['Sales'].sum().plot(kind='bar', ax=ax)
st.pyplot(fig)

# gender spending filtered
st.subheader("Gender Spending (Filtered)")
fig, ax = plt.subplots()
filtered.groupby('Gender')['Sales'].sum().plot(kind='bar', ax=ax)
st.pyplot(fig)

# insights
st.subheader("Smart Insights")

top_product = df.groupby('Product line')['Sales'].sum().idxmax()
low_product = df.groupby('Product line')['Sales'].sum().idxmin()
top_city = df.groupby('City')['Sales'].sum().idxmax()

st.success(f"Best Product: {top_product}")
st.warning(f"Low Product: {low_product}")
st.info(f"Top City: {top_city}")

# city based insights
st.subheader("Advanced Smart Insights")

city_data = df[df['City'] == city]

top_product_city = city_data.groupby('Product line')['Sales'].sum().idxmax()
low_product_city = city_data.groupby('Product line')['Sales'].sum().idxmin()
top_payment_city = city_data['Payment'].value_counts().idxmax()
top_gender_city = city_data.groupby('Gender')['Sales'].sum().idxmax()

st.success(f"In {city}, Best Product: {top_product_city}")
st.warning(f"In {city}, Low Product: {low_product_city}")
st.info(f"Most Used Payment: {top_payment_city}")
st.info(f"Highest Spending Gender: {top_gender_city}")

# model performance
st.subheader("Model Performance")
st.write("R2 Score:", r2_score(y_test, pred))

# prediction
st.subheader("AI Sales Prediction")

price = st.slider("Unit Price", int(df['Unit price'].min()), int(df['Unit price'].max()), 200)
qty = st.slider("Quantity", 1, 10, 2)
month = st.slider("Month", 1, 12, 5)
hour = st.slider("Hour", 0, 23, 12)

input_data = pd.DataFrame([[price, qty, month, hour]],
                          columns=['Unit price','Quantity','Month','Hour'])

for col in X.columns:
    if col not in input_data.columns:
        input_data[col] = 0

input_data = input_data[X.columns]

prediction = model.predict(input_data)
from sklearn.ensemble import RandomForestClassifier

# create label (HIGH / LOW sales)
df_ml['Sales_Class'] = (df_ml['Sales'] > df_ml['Sales'].median()).astype(int)

y_class = df_ml['Sales_Class']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_class, test_size=0.2)

clf = RandomForestClassifier()
clf.fit(X_train_c, y_train_c)


st.success(f"Predicted Sales: {prediction[0]:.2f}")

st.subheader(" Product Demand Prediction (Filtered)")

filtered_df = df[(df['City'] == city) & (df['Payment'] == payment)]

product_demand = filtered_df.groupby('Product line')['Sales'].mean().sort_values(ascending=False)

if len(product_demand) > 0:
    st.success(f"Top Demand Product: {product_demand.index[0]}")
    st.write(product_demand)
else:
    st.warning("No data available for selected filters")