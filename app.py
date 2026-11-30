import streamlit as st
import joblib
model=joblib.load('log_model.pkl')
# title of the app
st.title("Stream Application for Logistic Regression Model")
# subtitle of the app
st.subheader("This is a simple application to predict the outcome using Logistic Regression Model")
# given input from the user in number format
sp = st.number_input(label="Enter the value of sp", min_value=0.1, max_value=100.0, step=0.1)
sw= st.number_input(label="Enter the value of sw", min_value=0.1, max_value=100.0, step=0.1)
pl= st.number_input(label="Enter the value of pl", min_value=0.1, max_value=100.0, step=0.1)
pw= st.number_input(label="Enter the value of pw", min_value=0.1, max_value=100.0, step=0.1)
# creating button for prediction
if st.button(label="Predict"):
    # creating a list of input values
    #input_data = [[sp, sw, pl, pw]]
    response = model.predict([[sp, sw, pl, pw]])
    st.success(response[0])

    # responsible for making prediction using the model
   # response = model.predict(input_data)
    # making prediction using the model
    #prediction = model.predict(input_data)
    # displaying the prediction result
   # st.success(f"The predicted outcome is: {prediction[0]}")