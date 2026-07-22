from flask import Flask, render_template_string, request, jsonify
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pandas as pd
from datetime import datetime
import json

app = Flask(__name__)


np.random.seed(42)
n_samples = 1000


data = {
    'age': np.random.randint(22, 65, n_samples),
    'income_monthly': np.random.randint(30000, 300000, n_samples),
    'employment_years': np.random.randint(0, 30, n_samples),
    'credit_history_months': np.random.randint(0, 240, n_samples),
    'existing_loans': np.random.randint(0, 5, n_samples),
    'debt_to_income_ratio': np.random.uniform(0, 60, n_samples),
    'credit_score': np.random.randint(300, 850, n_samples),
    'payment_delays': np.random.randint(0, 10, n_samples),
    'savings_amount': np.random.randint(0, 1000000, n_samples),
    'property_owner': np.random.choice([0, 1], n_samples),
    'education_level': np.random.choice([1, 2, 3, 4], n_samples),  # 1-среднее, 2-бакалавр, 3-магистр, 4-PhD
}

df = pd.DataFrame(data)


df['approved'] = (
        (df['income_monthly'] > 50000) &
        (df['debt_to_income_ratio'] < 40) &
        (df['credit_score'] > 600) &
        (df['payment_delays'] < 3) &
        (df['employment_years'] > 1)
).astype(int)


X = df.drop('approved', axis=1)
y = df['approved']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)


HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CreditAI - Оценка кредитоспособности</title>
    <link href="https://fonts.googleapis.com/css2?family=Montserrat:wght@300;400;600;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        :root {
            --primary: #2563eb;
            --secondary: #3b82f6;
            --accent: #06b6d4;
            --success: #10b981;
            --danger: #ef4444;
            --warning: #f59e0b;
            --dark: #1e293b;
            --light: #f8fafc;
            --gradient: linear-gradient(135deg, #2563eb, #06b6d4);
        }

        body {
            font-family: 'Montserrat', sans-serif;
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: var(--dark);
            min-height: 100vh;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }

        /* Шапка */
        .header {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(20px);
            border-radius: 20px;
            padding: 30px;
            margin-bottom: 30px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }

        .header-content {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .logo {
            display: flex;
            align-items: center;
            gap: 15px;
        }

        .logo-icon {
            width: 60px;
            height: 60px;
            background: var(--gradient);
            border-radius: 15px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 2rem;
            color: white;
            box-shadow: 0 10px 30px rgba(37, 99, 235, 0.3);
        }

        .logo-text h1 {
            color: white;
            font-size: 2rem;
            font-weight: 700;
        }

        .logo-text p {
            color: #94a3b8;
            font-size: 0.9rem;
        }

        .ai-badge {
            background: rgba(6, 182, 212, 0.2);
            border: 1px solid rgba(6, 182, 212, 0.3);
            color: var(--accent);
            padding: 10px 20px;
            border-radius: 50px;
            display: flex;
            align-items: center;
            gap: 10px;
            font-weight: 600;
        }

        .ai-badge i {
            animation: pulse 2s infinite;
        }

        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }

        /* Основной контент */
        .main-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            margin-bottom: 30px;
        }

        /* Форма */
        .form-section {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(20px);
            border-radius: 20px;
            padding: 30px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }

        .form-title {
            color: white;
            font-size: 1.5rem;
            margin-bottom: 25px;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .form-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }

        .form-group {
            margin-bottom: 20px;
        }

        .form-group.full-width {
            grid-column: 1 / -1;
        }

        .form-label {
            display: block;
            color: #e2e8f0;
            margin-bottom: 8px;
            font-weight: 500;
            font-size: 0.9rem;
        }

        .form-input {
            width: 100%;
            padding: 12px 15px;
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 10px;
            color: white;
            font-family: 'Montserrat', sans-serif;
            font-size: 0.95rem;
            transition: all 0.3s ease;
        }

        .form-input:focus {
            outline: none;
            border-color: var(--accent);
            box-shadow: 0 0 0 3px rgba(6, 182, 212, 0.1);
            background: rgba(255, 255, 255, 0.15);
        }

        select.form-input {
            cursor: pointer;
        }

        select.form-input option {
            background: #1e293b;
            color: white;
        }

        .range-container {
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .range-value {
            color: var(--accent);
            font-weight: 600;
            min-width: 60px;
        }

        .btn {
            padding: 15px 40px;
            border: none;
            border-radius: 50px;
            font-weight: 600;
            cursor: pointer;
            font-size: 1rem;
            transition: all 0.3s ease;
            font-family: 'Montserrat', sans-serif;
            display: inline-flex;
            align-items: center;
            gap: 10px;
        }

        .btn-analyze {
            background: var(--gradient);
            color: white;
            width: 100%;
            justify-content: center;
            font-size: 1.1rem;
            margin-top: 20px;
            box-shadow: 0 10px 30px rgba(37, 99, 235, 0.3);
        }

        .btn-analyze:hover {
            transform: translateY(-3px);
            box-shadow: 0 15px 40px rgba(37, 99, 235, 0.5);
        }

        .btn-analyze:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }

        /* Результаты */
        .results-section {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(20px);
            border-radius: 20px;
            padding: 30px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }

        .result-card {
            background: rgba(255, 255, 255, 0.1);
            border-radius: 15px;
            padding: 25px;
            text-align: center;
            margin-bottom: 20px;
        }

        .score-circle {
            width: 150px;
            height: 150px;
            border-radius: 50%;
            background: var(--gradient);
            margin: 0 auto 20px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            box-shadow: 0 10px 30px rgba(37, 99, 235, 0.3);
            transition: all 0.5s ease;
        }

        .score-value {
            font-size: 3rem;
            font-weight: 700;
            color: white;
        }

        .score-label {
            color: rgba(255, 255, 255, 0.8);
            font-size: 0.9rem;
        }

        .decision-badge {
            display: inline-block;
            padding: 12px 30px;
            border-radius: 50px;
            font-weight: 700;
            font-size: 1.1rem;
            margin: 15px 0;
        }

        .approved {
            background: rgba(16, 185, 129, 0.2);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }

        .rejected {
            background: rgba(239, 68, 68, 0.2);
            color: #ef4444;
            border: 1px solid rgba(239, 68, 68, 0.3);
        }

        .details-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
            margin-top: 20px;
        }

        .detail-item {
            background: rgba(255, 255, 255, 0.05);
            padding: 15px;
            border-radius: 10px;
        }

        .detail-label {
            color: #94a3b8;
            font-size: 0.85rem;
            margin-bottom: 5px;
        }

        .detail-value {
            color: white;
            font-weight: 600;
            font-size: 1.1rem;
        }

        .risk-factors {
            margin-top: 20px;
        }

        .risk-title {
            color: white;
            font-weight: 600;
            margin-bottom: 15px;
        }

        .risk-item {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 10px;
            background: rgba(255, 255, 255, 0.05);
            border-radius: 8px;
            margin-bottom: 8px;
        }

        .risk-icon {
            width: 30px;
            height: 30px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.9rem;
        }

        .risk-high {
            background: rgba(239, 68, 68, 0.2);
            color: #ef4444;
        }

        .risk-medium {
            background: rgba(245, 158, 11, 0.2);
            color: #f59e0b;
        }

        .risk-low {
            background: rgba(16, 185, 129, 0.2);
            color: #10b981;
        }

        .risk-text {
            color: #e2e8f0;
            font-size: 0.9rem;
            flex: 1;
        }

        /* История */
        .history-section {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(20px);
            border-radius: 20px;
            padding: 30px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }

        .history-list {
            max-height: 400px;
            overflow-y: auto;
        }

        .history-item {
            background: rgba(255, 255, 255, 0.05);
            padding: 15px;
            border-radius: 10px;
            margin-bottom: 10px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .history-item:hover {
            background: rgba(255, 255, 255, 0.1);
        }

        .history-status {
            padding: 5px 15px;
            border-radius: 50px;
            font-weight: 600;
            font-size: 0.85rem;
        }

        .loading-spinner {
            display: none;
            text-align: center;
            padding: 40px;
        }

        .spinner {
            font-size: 3rem;
            color: var(--accent);
            animation: spin 1s linear infinite;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        @media (max-width: 768px) {
            .main-grid {
                grid-template-columns: 1fr;
            }

            .form-grid {
                grid-template-columns: 1fr;
            }

            .header-content {
                flex-direction: column;
                gap: 20px;
                text-align: center;
            }

            .details-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- Шапка -->
        <div class="header">
            <div class="header-content">
                <div class="logo">
                    <div class="logo-icon">
                        <i class="fas fa-brain"></i>
                    </div>
                    <div class="logo-text">
                        <h1>CreditAI</h1>
                        <p>Интеллектуальная оценка кредитоспособности</p>
                    </div>
                </div>
                <div class="ai-badge">
                    <i class="fas fa-robot"></i>
                    ИИ-анализ активен
                </div>
            </div>
        </div>

        <div class="main-grid">
            <!-- Форма -->
            <div class="form-section">
                <h2 class="form-title">
                    <i class="fas fa-file-invoice"></i>
                    Данные заявителя
                </h2>
                <form id="creditForm">
                    <div class="form-grid">
                        <div class="form-group">
                            <label class="form-label">Возраст</label>
                            <input type="number" class="form-input" id="age" required min="18" max="100" placeholder="25">
                        </div>
                        <div class="form-group">
                            <label class="form-label">Образование</label>
                            <select class="form-input" id="education">
                                <option value="1">Среднее</option>
                                <option value="2">Бакалавр</option>
                                <option value="3">Магистр</option>
                                <option value="4">PhD</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label class="form-label">Ежемесячный доход (₽)</label>
                            <input type="number" class="form-input" id="income" required placeholder="50000">
                        </div>
                        <div class="form-group">
                            <label class="form-label">Стаж работы (лет)</label>
                            <input type="number" class="form-input" id="employment" required min="0" max="50" placeholder="3">
                        </div>
                        <div class="form-group">
                            <label class="form-label">Кредитная история (мес.)</label>
                            <input type="number" class="form-input" id="creditHistory" required min="0" max="500" placeholder="36">
                        </div>
                        <div class="form-group">
                            <label class="form-label">Текущие кредиты</label>
                            <input type="number" class="form-input" id="existingLoans" required min="0" max="10" placeholder="0">
                        </div>
                        <div class="form-group">
                            <label class="form-label">Кредитный рейтинг</label>
                            <div class="range-container">
                                <input type="range" class="form-input" id="creditScore" min="300" max="850" value="650" style="flex: 1;">
                                <span class="range-value" id="creditScoreValue">650</span>
                            </div>
                        </div>
                        <div class="form-group">
                            <label class="form-label">Просрочки платежей</label>
                            <input type="number" class="form-input" id="paymentDelays" required min="0" max="50" placeholder="0">
                        </div>
                        <div class="form-group">
                            <label class="form-label">Накопления (₽)</label>
                            <input type="number" class="form-input" id="savings" required placeholder="100000">
                        </div>
                        <div class="form-group">
                            <label class="form-label">Долговая нагрузка (%)</label>
                            <div class="range-container">
                                <input type="range" class="form-input" id="debtRatio" min="0" max="100" value="30" style="flex: 1;">
                                <span class="range-value" id="debtRatioValue">30%</span>
                            </div>
                        </div>
                        <div class="form-group full-width">
                            <label class="form-label">Собственник недвижимости</label>
                            <select class="form-input" id="propertyOwner">
                                <option value="0">Нет</option>
                                <option value="1">Да</option>
                            </select>
                        </div>
                    </div>
                    <button type="submit" class="btn btn-analyze" id="analyzeBtn">
                        <i class="fas fa-calculator"></i>
                        Проанализировать
                    </button>
                </form>
            </div>

            <!-- Результаты -->
            <div class="results-section" id="resultsContainer">
                <h2 class="form-title">
                    <i class="fas fa-chart-pie"></i>
                    Результаты анализа
                </h2>
                <div id="resultsContent">
                    <div style="text-align: center; color: #94a3b8; padding: 60px 20px;">
                        <i class="fas fa-arrow-left" style="font-size: 3rem; margin-bottom: 20px;"></i>
                        <p>Заполните форму и нажмите "Проанализировать" для получения результатов</p>
                    </div>
                </div>
                <div class="loading-spinner" id="loadingSpinner">
                    <div class="spinner">
                        <i class="fas fa-spinner"></i>
                    </div>
                    <p style="color: white; margin-top: 20px;">ИИ анализирует данные...</p>
                </div>
            </div>
        </div>

        <!-- История запросов -->
        <div class="history-section">
            <h2 class="form-title">
                <i class="fas fa-history"></i>
                История запросов
            </h2>
            <div class="history-list" id="historyList">
                <p style="color: #94a3b8; text-align: center; padding: 20px;">
                    История запросов пуста
                </p>
            </div>
        </div>
    </div>

    <script>
        // Обновление значений слайдеров
        document.getElementById('creditScore').addEventListener('input', function() {
            document.getElementById('creditScoreValue').textContent = this.value;
        });

        document.getElementById('debtRatio').addEventListener('input', function() {
            document.getElementById('debtRatioValue').textContent = this.value + '%';
        });

        // История запросов
        let history = [];

        // Обработка формы
        document.getElementById('creditForm').addEventListener('submit', async function(e) {
            e.preventDefault();

            const btn = document.getElementById('analyzeBtn');
            const spinner = document.getElementById('loadingSpinner');
            const resultsContent = document.getElementById('resultsContent');

            // Показываем загрузку
            btn.disabled = true;
            spinner.style.display = 'block';
            resultsContent.style.display = 'none';

            // Собираем данные
            const formData = {
                age: parseInt(document.getElementById('age').value),
                education: parseInt(document.getElementById('education').value),
                income: parseInt(document.getElementById('income').value),
                employment: parseInt(document.getElementById('employment').value),
                creditHistory: parseInt(document.getElementById('creditHistory').value),
                existingLoans: parseInt(document.getElementById('existingLoans').value),
                creditScore: parseInt(document.getElementById('creditScore').value),
                paymentDelays: parseInt(document.getElementById('paymentDelays').value),
                savings: parseInt(document.getElementById('savings').value),
                debtRatio: parseInt(document.getElementById('debtRatio').value),
                propertyOwner: parseInt(document.getElementById('propertyOwner').value)
            };

            try {
                const response = await fetch('/analyze', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify(formData)
                });

                const result = await response.json();

                // Добавляем в историю
                history.unshift({
                    timestamp: new Date().toLocaleString(),
                    score: result.score,
                    decision: result.decision,
                    data: formData
                });

                // Обновляем результаты
                displayResults(result);
                updateHistory();

            } catch (error) {
                resultsContent.innerHTML = '<p style="color: #ef4444;">Ошибка анализа данных</p>';
            } finally {
                btn.disabled = false;
                spinner.style.display = 'none';
                resultsContent.style.display = 'block';
            }
        });

        function displayResults(result) {
            const resultsContent = document.getElementById('resultsContent');

            const scoreColor = result.score >= 70 ? '#10b981' : 
                               result.score >= 50 ? '#f59e0b' : '#ef4444';

            let riskFactorsHTML = '';
            result.risk_factors.forEach(factor => {
                let iconClass = 'risk-low';
                if (factor.level === 'high') iconClass = 'risk-high';
                else if (factor.level === 'medium') iconClass = 'risk-medium';

                riskFactorsHTML += `
                    <div class="risk-item">
                        <div class="risk-icon ${iconClass}">
                            <i class="fas fa-${factor.level === 'high' ? 'exclamation' : factor.level === 'medium' ? 'minus' : 'check'}"></i>
                        </div>
                        <div class="risk-text">${factor.factor}</div>
                    </div>
                `;
            });

            resultsContent.innerHTML = `
                <div class="result-card">
                    <div class="score-circle" style="background: ${scoreColor}">
                        <div class="score-value">${result.score}</div>
                        <div class="score-label">из 100</div>
                    </div>
                    <div class="decision-badge ${result.decision === 'Одобрено' ? 'approved' : 'rejected'}">
                        <i class="fas fa-${result.decision === 'Одобрено' ? 'check-circle' : 'times-circle'}"></i>
                        ${result.decision}
                    </div>
                    <p style="color: #94a3b8; margin-top: 10px;">
                        ${result.decision === 'Одобрено' ? 
                          'ИИ рекомендует одобрить кредитную заявку' : 
                          'ИИ рекомендует отказать в выдаче кредита'}
                    </p>
                </div>

                <div class="details-grid">
                    <div class="detail-item">
                        <div class="detail-label">Вероятность одобрения</div>
                        <div class="detail-value">${result.probability}%</div>
                    </div>
                    <div class="detail-item">
                        <div class="detail-label">Уровень риска</div>
                        <div class="detail-value" style="color: ${scoreColor}">${result.risk_level}</div>
                    </div>
                    <div class="detail-item">
                        <div class="detail-label">Рекомендуемая сумма</div>
                        <div class="detail-value">₽${result.recommended_amount.toLocaleString()}</div>
                    </div>
                    <div class="detail-item">
                        <div class="detail-label">Максимальный срок</div>
                        <div class="detail-value">${result.max_term} мес.</div>
                    </div>
                </div>

                <div class="risk-factors">
                    <div class="risk-title">Факторы риска</div>
                    ${riskFactorsHTML}
                </div>
            `;
        }

        function updateHistory() {
            const historyList = document.getElementById('historyList');

            if (history.length === 0) {
                historyList.innerHTML = '<p style="color: #94a3b8; text-align: center; padding: 20px;">История запросов пуста</p>';
                return;
            }

            historyList.innerHTML = history.map(item => `
                <div class="history-item">
                    <div>
                        <div style="color: white; font-weight: 600;">${item.timestamp}</div>
                        <div style="color: #94a3b8; font-size: 0.9rem;">
                            Доход: ₽${item.data.income.toLocaleString()} | 
                            Рейтинг: ${item.data.creditScore}
                        </div>
                    </div>
                    <div>
                        <span class="history-status ${item.decision === 'Одобрено' ? 'approved' : 'rejected'}">
                            ${item.decision} (${item.score}/100)
                        </span>
                    </div>
                </div>
            `).join('');
        }
    </script>
</body>
</html>
'''


@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.json


        features = np.array([[
            data['age'],
            data['income'],
            data['employment'],
            data['creditHistory'],
            data['existingLoans'],
            data['debtRatio'],
            data['creditScore'],
            data['paymentDelays'],
            data['savings'],
            data['propertyOwner'],
            data['education']
        ]])


        features_scaled = scaler.transform(features)


        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]


        score = min(100, max(0, int(probability[1] * 100)))


        decision = "Одобрено" if prediction == 1 else "Отклонено"


        if score >= 70:
            risk_level = "Низкий"
        elif score >= 50:
            risk_level = "Средний"
        else:
            risk_level = "Высокий"


        max_loan_amount = data['income'] * 12
        if risk_level == "Высокий":
            recommended_amount = 0
        elif risk_level == "Средний":
            recommended_amount = int(max_loan_amount * 0.3)
        else:
            recommended_amount = int(max_loan_amount * 0.5)


        if data['creditScore'] > 700:
            max_term = 60
        elif data['creditScore'] > 600:
            max_term = 36
        else:
            max_term = 12


        risk_factors = []

        if data['debtRatio'] > 40:
            risk_factors.append({
                'factor': 'Высокая долговая нагрузка',
                'level': 'high'
            })
        elif data['debtRatio'] > 30:
            risk_factors.append({
                'factor': 'Средняя долговая нагрузка',
                'level': 'medium'
            })

        if data['paymentDelays'] > 3:
            risk_factors.append({
                'factor': 'Наличие просрочек платежей',
                'level': 'high'
            })
        elif data['paymentDelays'] > 1:
            risk_factors.append({
                'factor': 'Незначительные просрочки',
                'level': 'medium'
            })

        if data['creditScore'] < 600:
            risk_factors.append({
                'factor': 'Низкий кредитный рейтинг',
                'level': 'high'
            })
        elif data['creditScore'] < 700:
            risk_factors.append({
                'factor': 'Средний кредитный рейтинг',
                'level': 'medium'
            })

        if data['employment'] < 1:
            risk_factors.append({
                'factor': 'Недостаточный стаж работы',
                'level': 'high'
            })

        if data['savings'] < data['income'] * 3:
            risk_factors.append({
                'factor': 'Недостаточные накопления',
                'level': 'medium'
            })

        if not risk_factors:
            risk_factors.append({
                'factor': 'Критические факторы риска отсутствуют',
                'level': 'low'
            })

        return jsonify({
            'score': score,
            'decision': decision,
            'probability': int(probability[1] * 100),
            'risk_level': risk_level,
            'recommended_amount': recommended_amount,
            'max_term': max_term,
            'risk_factors': risk_factors
        })

    except Exception as e:
        return jsonify({
            'error': str(e)
        }), 500


if __name__ == '__main__':
    print("=" * 60)
    print("🚀 CreditAI - Система оценки кредитоспособности")
    print("=" * 60)
    print("📱 Откройте в браузере: http://127.0.0.1:5000")
    print("💡 Для остановки нажмите Ctrl+C")
    print("=" * 60)
    app.run(debug=True, port=5000)