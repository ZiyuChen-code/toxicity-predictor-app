#!/usr/bin/env python
# coding: utf-8

# In[4]:


# app.py
import streamlit as st
from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# ✅ 加载模型和编码器
chem_tokenizer = AutoTokenizer.from_pretrained("seyonec/ChemBERTa-zinc-base-v1")
chem_model = AutoModel.from_pretrained("seyonec/ChemBERTa-zinc-base-v1").eval()

bio_tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
bio_model = AutoModel.from_pretrained("dmis-lab/biobert-base-cased-v1.1").eval()

import joblib
clf = joblib.load("trained_clf.pkl") # 已保存的分类器

le = LabelEncoder()
le.classes_ = np.load("label_classes.npy", allow_pickle=True)  # 需提前保存

# ✅ 文本编码函数
def encode(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

def predict_direct_evidence(chemical, disease):
    chem_vec = encode(chemical, chem_tokenizer, chem_model)
    bio_vec = encode(disease, bio_tokenizer, bio_model)
    features = np.concatenate([chem_vec, bio_vec]).reshape(1, -1)
    pred = clf.predict(features)
    return le.inverse_transform(pred)[0]

# ✅ 页面展示
st.title("毒性终点预测助手")
chemical = st.text_input("请输入化合物名称：")
disease = st.text_input("请输入疾病名称：")

if st.button("预测毒性证据类型"):
    if chemical and disease:
        result = predict_direct_evidence(chemical, disease)
        st.success(f"预测结果：{result}")
    else:
        st.warning("请完整输入化合物和疾病名！")


# In[ ]:




