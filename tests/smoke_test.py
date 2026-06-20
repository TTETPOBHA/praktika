import requests
import numpy as np
import os

BASE_URL = "http://localhost:8000"

def run_smoke_test():
    print("=" * 60)
    print("СТАРТ АВТОМАТИЧЕСКОГО SMOKE-ТЕСТИРОВАНИЯ СИСТЕМЫ COGNITIVE SATCOM")
    print("=" * 60)

    print("\n[ТЕСТ 1] Проверка коннекта к API и СУБД PostgreSQL (/health)...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            data = response.json()
            print(f" -> [УСПЕШНО] Статус: {data['status'].upper()}")
            print(f" -> Активная модель ИИ: {data['active_model']}")
            print(f" -> Соединение с PostgreSQL: {data['database_connected']}")
        else:
            print(f" -> [ОШИБКА] Сервер ответил кодом: {response.status_code}")
            return
    except Exception as e:
        print(f" -> [КРИТИЧЕСКАЯ ОШИБКА] Не удалось связаться с сервером: {e}")
        print("    Убедитесь, что контейнеры Docker запущены!")
        return

    print("\n[ТЕСТ 2] Отправка тестовой спектрограммы на классификацию (/predict)...")
    test_file = "temp_smoke_test.npy"

    np.save(test_file, np.random.normal(0, 1, (64, 64)).astype(np.float32))
    
    try:
        with open(test_file, 'rb') as f:
            files = {'file': (test_file, f, 'application/octet-stream')}
            response = requests.post(f"{BASE_URL}/predict", files=files)
            
        if response.status_code == 200:
            data = response.json()
            print(" -> [УСПЕШНО] Ответ получен:")
            print(f"    * Имя файла: {data['filename']}")
            print(f"    * Распознанный класс: {data['predicted_class'].upper()}")
            print(f"    * Уверенность ИИ: {data['confidence'] * 100:.2f}%")
            print(f"    * Задержка инференса: {data['latency_ms']:.2f} мс")
        else:
            print(f" -> [ОШИБКА] Код ответа сервера: {response.status_code}")
            print(f"    Детали: {response.text}")
    except Exception as e:
        print(f" -> [ОШИБКА] Не удалось отправить запрос: {e}")
    finally:
        if os.path.exists(test_file):
            os.remove(test_file)


    print("\n[ТЕСТ 3] Чтение логов из реляционной СУБД PostgreSQL (/stats)...")
    try:
        response = requests.get(f"{BASE_URL}/stats")
        if response.status_code == 200:
            data = response.json()
            print(" -> [УСПЕШНО] Данные статистики из Postgres выгружены:")
            print(f"    * Всего записей в логах БД: {data['total_requests_logged']}")
            print(f"    * Среднее время обработки (latency): {data['average_latency_ms']} мс")
            print(f"    * Распределение по классам: {data['class_distribution_stats']}")
        else:
            print(f" -> [ОШИБКА] Код ответа сервера: {response.status_code}")
    except Exception as e:
        print(f" -> [ОШИБКА] Не удалось получить статистику: {e}")

    print("\n" + "=" * 60)
    print("ТЕСТИРОВАНИЕ ЗАВЕРШЕНО")
    print("=" * 60)

if __name__ == "__main__":
    run_smoke_test()