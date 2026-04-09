# GBMA: Generalized Bayesian Model Averaging

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

## О методе

GBMA (Generalized Bayesian Model Averaging) — обобщение классического BMA, позволяющее учитывать не только правдоподобие моделей, но и произвольный штрафной функционал $\Phi(M_k, D)$ (сложность, устойчивость, калибровку).

### Ключевая формула

$$
w_k \propto p(M_k) \cdot p(D \mid M_k) \cdot e^{-\lambda \Phi(M_k, D)}
$$

### Теоретические результаты

1. **Вариационная эквивалентность** — GBMA решает задачу минимизации $D_{KL}(w\|q) + \lambda \mathbb{E}_w[\Phi]$
2. **PAC-Bayes оценка** — вероятностная граница обобщающей способности
3. **Асимптотическая нормальность** — аналог теоремы Бернштейна–фон Мизеса
4. **Оптимальный режим** — $\lambda \sim c\sqrt{n}$

## Установка

```bash
pip install -r requirements.txt
```

## Быстрый старт
```python
from src.gbma import GBMA
import numpy as np

# Данные
prior = np.array([0.33, 0.33, 0.34])
likelihood = np.array([0.8, 0.6, 0.7])
phi = np.array([0.1, 0.5, 0.2])
lambda_reg = 5.0

# GBMA
model = GBMA(lambda_reg, prior, phi, likelihood)
weights = model.weights()
print(f"Веса: {weights}")
```
## Результаты экспериментов
| Датасет   | BMA  | GBMA(√n) | Улучшение |
|-----------|-----|-----------|-------------|
| Synthetic (RMSE) | 0.490 | 0.490 | 0.486 | 0.8% |
| California Housing (RMSE)	| 0.524	| 0.502	| 4.2% | 
| Iris (Accuracy) | 0.967 | 0.973 | 0.6 п.п. |
| Breast Cancer (Accuracy) | 0.965 | 1.000 | 3.5 п.п. |

## Структура репозитория
```text
GBMA/
├── src/               # Исходный код
├── notebooks/         # Jupyter ноутбук с экспериментами
├── paper/             # Презентация
├── pics/              # Графики
└── results/           # Таблицы результатов
```
# Лицензия
``MIT``

## Контакты
``Черкасов Борис Юрьевич — boris.cherkasov@outlook.com``