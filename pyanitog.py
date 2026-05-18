import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
plt.style.use('seaborn-v0_8-darkgrid') 
sns.set_palette('Set2') 

df = sns.load_dataset("titanic") 
print("Первые 5 строк") 
print(df.head()) 
print(f"Размер датасета: {df.shape[0]} строк, {df.shape[1]} колонок") 
print("Информация: ", df.info()) 
print("Статистика:", df.describe())
print("Выживаемость по полу", df.groupby('sex')['survived'].mean())
plt.figure(figsize=(6,4))
sns.barplot(x='sex', y='survived', data=df)
plt.title("Выживаемость: мужчины vs женщины")
plt.ylabel("Доля выживших")
plt.show()