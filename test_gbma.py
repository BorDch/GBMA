# test_gbma.py
import sys
sys.path.append('.')

import numpy as np
from src.gbma import GBMA

def test_gbma_import():
    """Тест 1: проверка импорта класса"""
    try:
        from src.gbma import GBMA
        print("✅ Импорт GBMA успешен")
        return True
    except ImportError as e:
        print(f"❌ Ошибка импорта: {e}")
        return False

def test_gbma_weights():
    """Тест 2: проверка вычисления весов"""
    print("\n--- Тест 2: Вычисление весов ---")
    
    # Исходные данные
    prior = np.array([0.2, 0.5, 0.3])
    likelihood = np.array([0.8, 0.6, 0.7])
    phi = np.array([0.1, 0.5, 0.2])
    lambda_reg = 5.0
    
    # Ожидаемые веса (рассчитаны вручную)
    # w_k ∝ prior_k * likelihood_k * exp(-lambda * phi_k)
    # exp(-5*0.1)=0.6065, exp(-5*0.5)=0.0821, exp(-5*0.2)=0.3679
    # числители: 0.2*0.8*0.6065=0.09704, 0.5*0.6*0.0821=0.02463, 0.3*0.7*0.3679=0.07726
    # сумма = 0.19893
    # веса: 0.09704/0.19893=0.4878, 0.02463/0.19893=0.1238, 0.07726/0.19893=0.3884
    expected = np.array([0.4878, 0.1238, 0.3884])
    
    # Вычисление
    model = GBMA(lambda_reg=lambda_reg, prior=prior, phi=phi, likelihood=likelihood)
    weights = model.weights()
    
    print(f"Вычисленные веса: {weights}")
    print(f"Ожидаемые веса:    {expected}")
    
    if np.allclose(weights, expected, atol=1e-4):
        print("✅ Веса вычислены верно")
        return True
    else:
        print("❌ Веса вычислены неверно")
        return False

def test_gbma_bma_case():
    """Тест 3: проверка что при λ=0 GBMA = BMA"""
    print("\n--- Тест 3: GBMA при λ=0 (должен совпадать с BMA) ---")
    
    prior = np.array([0.2, 0.5, 0.3])
    likelihood = np.array([0.8, 0.6, 0.7])
    phi = np.array([0.1, 0.5, 0.2])
    
    # BMA веса (λ=0)
    # w_k ∝ prior_k * likelihood_k
    # числители: 0.2*0.8=0.16, 0.5*0.6=0.30, 0.3*0.7=0.21
    # сумма = 0.67
    # веса: 0.16/0.67=0.2388, 0.30/0.67=0.4478, 0.21/0.67=0.3134
    expected_bma = np.array([0.2388, 0.4478, 0.3134])
    
    # GBMA с λ=0
    model = GBMA(lambda_reg=0, prior=prior, phi=phi, likelihood=likelihood)
    weights_gbma = model.weights()
    
    print(f"BMA веса:          {expected_bma}")
    print(f"GBMA(λ=0) веса:    {weights_gbma}")
    
    if np.allclose(weights_gbma, expected_bma, atol=1e-4):
        print("✅ GBMA(λ=0) совпадает с BMA")
        return True
    else:
        print("❌ GBMA(λ=0) не совпадает с BMA")
        return False

def test_gbma_extreme_lambda():
    """Тест 4: проверка поведения при экстремальных λ"""
    print("\n--- Тест 4: Поведение при экстремальных λ ---")
    
    prior = np.array([0.2, 0.5, 0.3])
    likelihood = np.array([0.8, 0.6, 0.7])
    phi = np.array([0.1, 0.5, 0.2])
    
    # При λ → ∞ веса должны сходиться к модели с минимальным phi
    # минимальный phi = 0.1 (модель 1)
    model_large = GBMA(lambda_reg=1e10, prior=prior, phi=phi, likelihood=likelihood)
    weights_large = model_large.weights()
    
    print(f"λ=1e10 веса: {weights_large}")
    print(f"Ожидается доминирование модели 1 (индекс 0)")
    
    if np.argmax(weights_large) == 0:
        print("✅ При λ→∞ доминирует модель с минимальным штрафом")
        return True
    else:
        print("❌ При λ→∞ доминирует не та модель")
        return False

def run_all_tests():
    print("="*60)
    print("ЗАПУСК ТЕСТОВ ДЛЯ GBMA")
    print("="*60)
    
    tests = [
        test_gbma_import,
        test_gbma_weights,
        test_gbma_bma_case,
        test_gbma_extreme_lambda,
    ]
    
    passed = 0
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("="*60)
    print(f"РЕЗУЛЬТАТ: {passed}/{len(tests)} тестов пройдено")
    print("="*60)
    
    if passed == len(tests):
        print("Все тесты пройдены! GBMA работает корректно.")
    else:
        print("Некоторые тесты не пройдены. Проверьте реализацию.")

if __name__ == "__main__":
    run_all_tests()