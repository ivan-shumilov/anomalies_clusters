

import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

if not os.path.exists('graphics'):
    os.makedirs('graphics')

file_path = '/home/work/20114895@sigma.sbrf.ru/clusters_anomalies/files/TEMP_DOWNLOAD_OSE_DATA.csv'

df = pd.read_csv(file_path, sep=';', encoding='cp1251')
df.rename(columns={
    df.columns[0]: 'period_date',
    df.columns[1]: 'project_name',
    df.columns[11]: 'limit',
    df.columns[12]: 'quote',
    df.columns[13]: 'usage'
}, inplace=True)

selected_columns = ['period_date', 'project_name', 'limit', 'quote', 'usage']
result_df = df[selected_columns]

def safe_replace_comma(value):
    if isinstance(value, str):
        return value.replace(',', '.')
    return value

grouped_data = result_df.groupby('project_name').agg({
    'period_date': list,
    'limit': lambda x: x.apply(safe_replace_comma).tolist(),
    'quote': lambda x: x.apply(safe_replace_comma).tolist(),
    'usage': lambda x: x.apply(safe_replace_comma).tolist()
}).reset_index()


class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


index = 0
for i in range(len(grouped_data)):
    project_name = grouped_data.iloc[i]['project_name']
    dates = grouped_data.iloc[i]['period_date']
    limits = grouped_data.iloc[i]['limit']
    quotes = grouped_data.iloc[i]['quote']
    usages = grouped_data.iloc[i]['usage']

    print(f'\nОбработка проекта: {project_name}')

    # Приведение данных к однородному типу float32
    limits = np.array(limits, dtype=float)
    quotes = np.array(quotes, dtype=float)
    usages = np.array(usages, dtype=float)

    # Формируем матрицу признаков
    X = np.column_stack([limits, quotes, usages]).astype(np.float32)

    # Нормализуем данные
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Преобразуем в Tensor
    X_tensor = torch.FloatTensor(X_scaled)

    # Модель и обучение
    input_dim = X.shape[1]
    model = Autoencoder(input_dim)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 100
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_tensor)
        loss = criterion(outputs, X_tensor)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 20 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

    # Качество реконструкции
    model.eval()
    with torch.no_grad():
        reconstructed = model(X_tensor)
        reconstruction_errors = ((X_tensor - reconstructed)**2).mean(dim=1).detach().cpu().numpy()

    # Рассчёт индивидуального порога
    feature_thresholds = np.percentile(reconstruction_errors, 95)

    # Индексация аномалий
    anomaly_indices = reconstruction_errors > feature_thresholds

    # Исключаем одиночные всплески, сохраняя продолжительные аномалии
    filtered_anomalies = np.zeros_like(anomaly_indices)
    start = None
    for j in range(len(anomaly_indices)):
        if anomaly_indices[j]:
            if start is None:
                start = j
        elif start is not None:
            length = j - start
            if length >= 2:
                filtered_anomalies[start:j] = True
            start = None

    # Дополнительная фильтрация по длительности аномальной последовательности
    final_anomalies = filtered_anomalies.copy()

    # Фрейм с аномалиями
    new_group_data = pd.DataFrame({
        'period_date': dates,
        'limit': limits,
        'quote': quotes,
        'usage': usages,
        'anomaly': final_anomalies
    })

    # Вывод найденных аномалий
    print("\nНайденные аномалии:")
    print(new_group_data[new_group_data['anomaly']][['period_date', 'limit', 'usage', 'quote']])

    # Графики визуализации
    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(12, 10))

    # График MSE
    axes[0].plot(dates, reconstruction_errors, label='Ошибка восстановления', color='orange')
    axes[0].axhline(y=feature_thresholds, color='r', linestyle='--', label=f'Порог ({feature_thresholds:.4f})')
    axes[0].set_xlabel('Дата')
    axes[0].set_ylabel('MSE (ошибка восстановления)')
    axes[0].legend()
    axes[0].set_title(f'Ошибка реконструкции для проекта "{project_name}"')
    axes[0].tick_params(axis='x', rotation=45)

    # Временные ряды
    axes[1].plot(dates, limits, label='Limit', color='b')
    axes[1].plot(dates, quotes, label='Quote', color='g')
    axes[1].plot(dates, usages, label='Usage', color='m')

    # Показываем аномальные точки
    axes[1].scatter(
        np.array(dates)[final_anomalies],
        np.array(limits)[final_anomalies], marker='o', s=100, facecolors='b', edgecolors='black', linewidth=2, label='Anomaly (Limit)'
    )  # Закрашенные синим круга для Limit

    axes[1].scatter(
        np.array(dates)[final_anomalies],
        np.array(quotes)[final_anomalies], marker='o', s=100, facecolors='g', edgecolors='black', linewidth=2, label='Anomaly (Quote)'
    )  # Закрашенные зеленым круга для Quote

    axes[1].scatter(
        np.array(dates)[final_anomalies],
        np.array(usages)[final_anomalies], marker='o', s=100, facecolors='m', edgecolors='black', linewidth=2, label='Anomaly (Usage)'
    )  # Закрашенные сиреневым круга для Usage

    axes[1].set_xlabel('Дата')
    axes[1].set_ylabel('Значения')
    axes[1].legend()
    axes[1].set_title(f'Временные ряды Limit, Quote и Usage для проекта "{project_name}"')
    axes[1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    #plt.show()
    plt.savefig(f'graphics/anomaly_detection_{project_name}.png')
