import streamlit as st
import langchain_helper
st.title("Restaurant Name and Menu Gen")
cuisine=st.sidebar.selectbox("Pick a cuisine",('Indian','Mexican',))



if cuisine:
    response=langchain_helper.rest_name_gen(cuisine)
    #st.header(response['rest_name'])
    #menu=response['menu_items']
    #st.write("Menu items:")

    st.write(response)