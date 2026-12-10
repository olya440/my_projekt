import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def prepare_and_train(df):
    """
    Агрегирует данные, обучает Isolation Forest и возвращает
    модель, скалер и агрегированный датафрейм для поиска.
    """
    # 1. Агрегация до уровня студента
    student_stats = df.groupby('student_id').agg({
        'score': ['mean', 'std', 'count'],
        'interaction_id': 'count'
    }).reset_index()

    student_stats.columns = ['student_id', 'avg_score', 'score_std', 'attempts', 'total_interactions']
    student_stats['score_std'] = student_stats['score_std'].fillna(0)

    features = ['avg_score', 'score_std', 'attempts', 'total_interactions']
    X = student_stats[features].values

    # 2. Масштабирование
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Обучение (параметры из нашего эксперимента)
    clf = IsolationForest(
        n_estimators=100,
        max_samples=256,
        contamination=0.02,
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_scaled)

    # 4. Расчет scores для всех
    scores = clf.decision_function(X_scaled)
    student_stats['anomaly_score'] = scores
    student_stats['is_anomaly'] = scores < clf.offset_

    return clf, scaler, student_stats, features


def get_top_anomalies(student_stats, top_n=10):
    """Возвращает топ-N самых аномальных студентов."""
    top = student_stats.nsmallest(top_n, 'anomaly_score')
    return top[['student_id', 'avg_score', 'score_std', 'attempts',
                'total_interactions', 'anomaly_score']].to_dict('records')